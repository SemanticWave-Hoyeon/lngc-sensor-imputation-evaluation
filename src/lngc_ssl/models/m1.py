"""M1 - factorized SSL model (Plan v4.3 §5.12).

Stages:
  1. VariateTokenizer (no vessel_emb)                - §5.2
  2. TemporalProjector or TemporalEncoderT60        - §5.3
  3. CrossVariableEncoder (CD attention + masking)   - §5.4
  4. masked_pool over D_active                       - §5.5
  5. ProjectionHeads -> (z_core, z_context)           - §5.6
  6. Aux heads: recon (per-sensor), future, context, adv, contrast

`encode()` returns frozen-eval embeddings (no aux heads, no SSL mask).
`forward_train()` runs the full multi-loss pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schema import N_SENSORS_TOTAL
from ..utils.attn import flash_attention
from .cross_var import CrossVariableEncoder, masked_pool
from .heads import (
    AdversarialContextHead, ContextHead, ContrastiveHead,
    FuturePredictor, ProjectionHeads, ReconstructionHead, SummaryPreservationHead,
)
from .hf_encoder import HFTransformerEncoder
from .temporal import TemporalEncoderT60, TemporalProjector
from .tokenizer import VariateTokenizer


@dataclass
class M1Config:
    n_sensors_total: int = N_SENSORS_TOTAL
    T: int = 10
    d_model: int = 256
    d_core: int = 128
    d_context: int = 64
    temporal_depth: int = 2
    temporal_heads: int = 4
    cross_var_depth: int = 2
    cross_var_heads: int = 8
    dropout: float = 0.1
    ffn_mult: int = 4
    n_vessels: int = 5
    n_vessel_states: int = 4
    n_me_modes: int = 6
    n_ge_modes: int = 5
    n_modes_for_adv: int = 6        # me_mode is the adversarial mode label
    n_slots: int = 0
    slot_depth: int = 1
    slot_heads: int = 8
    slot_ffn_mult: int = 4
    summary_preservation_stats: int = 0
    use_sensor_metadata: bool = False
    sensor_metadata_scale: float = 1.0
    encoder_backend: str = "native"  # "native" | "hf"

    def asdict(self) -> Dict[str, Any]:
        return asdict(self)


class SlotPooling(nn.Module):
    """Learned multi-slot pooling over sensor tokens.

    This is the experimental slot-pooling switch: keep the M1 encoder and losses, but replace
    mean pooling with K learned latent slots that attend to sensor tokens.
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int,
        n_heads: int,
        depth: int = 1,
        ffn_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if n_slots <= 0:
            raise ValueError("n_slots must be positive for SlotPooling")
        self.n_slots = int(n_slots)
        self.slots = nn.Parameter(torch.empty(n_slots, d_model))
        nn.init.normal_(self.slots, mean=0.0, std=d_model ** -0.5)
        self.layers = nn.ModuleList()
        for _ in range(int(depth)):
            self.layers.append(nn.ModuleDict({
                "slot_norm": nn.LayerNorm(d_model),
                "token_norm": nn.LayerNorm(d_model),
                "cross_attn": nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=n_heads,
                    dropout=dropout,
                    batch_first=True,
                ),
                "ffn_norm": nn.LayerNorm(d_model),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, d_model * ffn_mult),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * ffn_mult, d_model),
                    nn.Dropout(dropout),
                ),
            }))
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, sensor_valid_mask: torch.Tensor) -> torch.Tensor:
        """Return slot tokens [B, K, d_model]."""
        B = tokens.shape[0]
        slots = self.slots.unsqueeze(0).expand(B, -1, -1)
        key_padding_mask = ~sensor_valid_mask.bool()
        for layer in self.layers:
            q = layer["slot_norm"](slots)
            kv = layer["token_norm"](tokens)
            attn = self._cross_attention(layer["cross_attn"], q, kv, key_padding_mask)
            slots = slots + attn
            slots = slots + layer["ffn"](layer["ffn_norm"](slots))
        return self.out_norm(slots)

    def _cross_attention(
        self,
        mha: nn.MultiheadAttention,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Use flash-attn for slot cross-attention while preserving MHA weights."""
        B, S_q, d_model = q_in.shape
        S_k = kv_in.shape[1]
        H = int(mha.num_heads)
        Dh = d_model // H
        w = mha.in_proj_weight
        b = mha.in_proj_bias
        q = F.linear(q_in, w[:d_model], b[:d_model] if b is not None else None)
        k = F.linear(kv_in, w[d_model:2 * d_model], b[d_model:2 * d_model] if b is not None else None)
        v = F.linear(kv_in, w[2 * d_model:], b[2 * d_model:] if b is not None else None)
        q = q.reshape(B, S_q, H, Dh).transpose(1, 2)
        k = k.reshape(B, S_k, H, Dh).transpose(1, 2)
        v = v.reshape(B, S_k, H, Dh).transpose(1, 2)
        dropout_p = float(mha.dropout) if self.training else 0.0
        out = flash_attention(
            q, k, v,
            key_padding_mask=key_padding_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        if out is None:
            keep = ~key_padding_mask
            sdpa_mask = keep[:, None, None, :]
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=sdpa_mask,
                dropout_p=dropout_p,
                is_causal=False,
            )
        out = out.transpose(1, 2).reshape(B, S_q, d_model)
        return mha.out_proj(out)


class M1Model(nn.Module):
    KIND: str = "m1"

    def __init__(self, cfg: M1Config):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = VariateTokenizer(
            n_sensors_total=cfg.n_sensors_total, T=cfg.T,
            d_model=cfg.d_model, dropout=cfg.dropout,
            use_sensor_metadata=cfg.use_sensor_metadata,
            sensor_metadata_scale=cfg.sensor_metadata_scale,
        )
        if cfg.T <= 12:
            self.temporal_enc = TemporalProjector(
                d_model=cfg.d_model, depth=cfg.temporal_depth,
                ffn_mult=cfg.ffn_mult, dropout=cfg.dropout,
            )
            self._temporal_path = "projector"
        else:
            self.temporal_enc = TemporalEncoderT60(
                d_model=cfg.d_model, depth=cfg.temporal_depth,
                n_heads=cfg.temporal_heads, T=cfg.T, dropout=cfg.dropout,
            )
            self._temporal_path = "t60"
        backend = str(cfg.encoder_backend).lower()
        if backend in {"native", "local", "custom"}:
            self.cross_var_enc = CrossVariableEncoder(
                d_model=cfg.d_model, depth=cfg.cross_var_depth,
                n_heads=cfg.cross_var_heads, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout,
            )
            self._cross_var_backend = "native"
        elif backend in {"hf", "huggingface", "transformers"}:
            self.cross_var_enc = HFTransformerEncoder(
                d_model=cfg.d_model, depth=cfg.cross_var_depth,
                n_heads=cfg.cross_var_heads, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout,
            )
            self._cross_var_backend = "hf"
        else:
            raise ValueError(f"unknown encoder_backend={cfg.encoder_backend}")
        self.slot_pool = None
        if int(cfg.n_slots) > 0:
            self.slot_pool = SlotPooling(
                d_model=cfg.d_model,
                n_slots=int(cfg.n_slots),
                n_heads=int(cfg.slot_heads),
                depth=int(cfg.slot_depth),
                ffn_mult=int(cfg.slot_ffn_mult),
                dropout=cfg.dropout,
            )
        self.proj_heads = ProjectionHeads(
            d_model=cfg.d_model, d_core=cfg.d_core, d_context=cfg.d_context,
        )
        self.recon_head = ReconstructionHead(
            d_full=cfg.d_core + cfg.d_context, n_sensors_total=cfg.n_sensors_total, T=cfg.T,
        )
        self.summary_head = None
        if int(cfg.summary_preservation_stats) > 0:
            self.summary_head = SummaryPreservationHead(
                d_full=cfg.d_core + cfg.d_context,
                n_sensors_total=cfg.n_sensors_total,
                n_stats=int(cfg.summary_preservation_stats),
            )
        self.future_predictor = FuturePredictor(d_core=cfg.d_core)
        self.context_head = ContextHead(
            d_context=cfg.d_context,
            n_vessels=cfg.n_vessels, n_vessel_states=cfg.n_vessel_states,
            n_me_modes=cfg.n_me_modes, n_ge_modes=cfg.n_ge_modes,
        )
        self.adv_head = AdversarialContextHead(
            d_core=cfg.d_core, n_vessels=cfg.n_vessels, n_modes=cfg.n_modes_for_adv,
        )
        self.contrast_head = ContrastiveHead(d_core=cfg.d_core, d_proj=cfg.d_core)

    # ------------------------------------------------------------- helpers
    def _temporal(self, tokens: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Dispatch to the right temporal stage. T60 needs raw values; projector
        needs already-tokenized variate vectors."""
        if self._temporal_path == "t60":
            return self.temporal_enc(x)
        return self.temporal_enc(tokens)

    def _pool(self, h: torch.Tensor, sensor_valid_mask: torch.Tensor) -> torch.Tensor:
        if self.slot_pool is None:
            return masked_pool(h, sensor_valid_mask)
        slots = self.slot_pool(h, sensor_valid_mask)
        return slots.mean(dim=1)

    def _pool_with_slots(self, h: torch.Tensor, sensor_valid_mask: torch.Tensor):
        if self.slot_pool is None:
            return masked_pool(h, sensor_valid_mask), None
        slots = self.slot_pool(h, sensor_valid_mask)
        return slots.mean(dim=1), slots

    # --------------------------------------------------------------- encode
    def _encode_impl(
        self,
        x: torch.Tensor,
        sensor_ids: torch.Tensor,
        missing_mask: torch.Tensor,
        sensor_valid_mask: torch.Tensor,
    ):
        tokens = self.tokenizer(x, sensor_ids, missing_mask)
        h = self._temporal(tokens, x)
        h = self.cross_var_enc(h, sensor_valid_mask)
        h_pooled = self._pool(h, sensor_valid_mask)
        return self.proj_heads(h_pooled)

    @torch.inference_mode()
    def encode(
        self,
        x: torch.Tensor,                  # [B, D_active, T] (NaN already replaced)
        sensor_ids: torch.Tensor,         # [B, D_active] int64 global IDs
        missing_mask: torch.Tensor,       # [B, D_active, T] in {0,1}
        sensor_valid_mask: torch.Tensor,  # [B, D_active] bool (True=keep)
    ):
        """Frozen-eval embedding extraction. No SSL mask, no aux heads."""
        return self._encode_impl(x, sensor_ids, missing_mask, sensor_valid_mask)

    def encode_train(
        self,
        x: torch.Tensor,
        sensor_ids: torch.Tensor,
        missing_mask: torch.Tensor,
        sensor_valid_mask: torch.Tensor,
    ):
        """Training-time embedding path for censored-view alignment."""
        return self._encode_impl(x, sensor_ids, missing_mask, sensor_valid_mask)

    # ------------------------------------------------------------- training
    def forward_train(
        self,
        batch: Dict[str, torch.Tensor],
        ssl_mask: torch.Tensor,           # [B, D_active, T] bool - SSL mask positions
        lambda_adv: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """All-aux-head forward pass. Plan §5.12 + review item 14:
        the SSL mask MUST be applied to the encoder input, not just to loss."""
        x = batch["x"]                                      # [B, D, T]
        sensor_ids = batch["sensor_ids"]                    # [B, D]
        missing_mask = batch["missing_mask"]                # [B, D, T]
        sensor_valid = batch["sensor_valid_mask"]           # [B, D]
        active_sensor_ids = sensor_ids                      # alias for recon head

        # ---- review item 14: mask MUST hit the encoder input
        x_masked = x.clone()
        x_masked = x_masked.masked_fill(ssl_mask, 0.0)
        # The encoder also sees the SSL mask via the missing channel
        # (so it can't tell apart "originally NaN" from "SSL-masked").
        missing_input = (missing_mask.bool() | ssl_mask).to(missing_mask.dtype)

        tokens = self.tokenizer(x_masked, sensor_ids, missing_input)
        h = self._temporal(tokens, x_masked)
        h = self.cross_var_enc(h, sensor_valid)
        h_pooled, slots = self._pool_with_slots(h, sensor_valid)
        z_core, z_context = self.proj_heads(h_pooled)
        z_full = torch.cat([z_core, z_context], dim=-1)

        x_recon = self.recon_head(z_full, active_sensor_ids)            # [B, D, T]
        summary_pred = (
            self.summary_head(z_full, active_sensor_ids)
            if self.summary_head is not None else None
        )
        z_future_pred = self.future_predictor(z_core)
        ctx_logits = self.context_head(z_context)
        adv_v_logits, adv_m_logits = self.adv_head(z_core, lambda_adv)
        z_contrast = self.contrast_head(z_core)

        return {
            "z_core": z_core, "z_context": z_context, "z_full": z_full,
            "slots": slots,
            "x_recon": x_recon,
            "summary_pred": summary_pred,
            "z_future_pred": z_future_pred,
            "ctx_logits": ctx_logits,
            "adv_v_logits": adv_v_logits,
            "adv_m_logits": adv_m_logits,
            "z_contrast": z_contrast,
        }

    @torch.inference_mode()
    def encode_future(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode the FUTURE window (Plan §5.8 target for L_future).
        batch must contain x_future / missing_mask_future / sensor_ids / sensor_valid_mask."""
        return self.encode(
            x=batch["x_future"],
            sensor_ids=batch["sensor_ids"],
            missing_mask=batch["missing_mask_future"],
            sensor_valid_mask=batch["sensor_valid_mask"],
        )[0]                              # z_core

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

