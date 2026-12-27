"""M0 — vanilla SSL baseline (Plan v4.3 §6).

Same backbone as M1 but:
  - single z_full projection (no z_core / z_context split)
  - reconstruction loss only (uniform random mask in the trainer)
  - no contrast / future / context / adversarial / decorr heads

For downstream evaluation parity (so probes can request `z_core` from M0),
we expose `encode()` that returns `z_full[:, :d_core]` as `z_core` and
`z_full[:, d_core:]` as `z_context`. This is just a slice — there's no
factorization training signal in M0 to make the slice meaningful, but it
keeps the eval API uniform across M0 / M1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

import torch
import torch.nn as nn

from ..data.schema import N_SENSORS_TOTAL
from .cross_var import CrossVariableEncoder, masked_pool
from .heads import ReconstructionHead
from .temporal import TemporalEncoderT60, TemporalProjector
from .tokenizer import VariateTokenizer


@dataclass
class M0Config:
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

    def asdict(self) -> Dict[str, Any]:
        return asdict(self)


class M0Model(nn.Module):
    KIND: str = "m0"

    def __init__(self, cfg: M0Config):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = VariateTokenizer(
            n_sensors_total=cfg.n_sensors_total, T=cfg.T,
            d_model=cfg.d_model, dropout=cfg.dropout,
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
        self.cross_var_enc = CrossVariableEncoder(
            d_model=cfg.d_model, depth=cfg.cross_var_depth,
            n_heads=cfg.cross_var_heads, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout,
        )
        self.proj = nn.Linear(cfg.d_model, cfg.d_core + cfg.d_context)
        nn.init.xavier_uniform_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.recon_head = ReconstructionHead(
            d_full=cfg.d_core + cfg.d_context,
            n_sensors_total=cfg.n_sensors_total, T=cfg.T,
        )

    def _temporal(self, tokens: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self._temporal_path == "t60":
            return self.temporal_enc(x)
        return self.temporal_enc(tokens)

    @torch.inference_mode()
    def encode(self, x, sensor_ids, missing_mask, sensor_valid_mask):
        tokens = self.tokenizer(x, sensor_ids, missing_mask)
        h = self._temporal(tokens, x)
        h = self.cross_var_enc(h, sensor_valid_mask)
        h_pooled = masked_pool(h, sensor_valid_mask)
        z_full = self.proj(h_pooled)
        return z_full[:, :self.cfg.d_core], z_full[:, self.cfg.d_core:]

    def forward_train(
        self,
        batch: Dict[str, torch.Tensor],
        ssl_mask: torch.Tensor,
        lambda_adv: float = 0.0,            # ignored
    ) -> Dict[str, torch.Tensor]:
        x = batch["x"]
        sensor_ids = batch["sensor_ids"]
        missing_mask = batch["missing_mask"]
        sensor_valid = batch["sensor_valid_mask"]

        x_masked = x.masked_fill(ssl_mask, 0.0)
        missing_input = (missing_mask.bool() | ssl_mask).to(missing_mask.dtype)

        tokens = self.tokenizer(x_masked, sensor_ids, missing_input)
        h = self._temporal(tokens, x_masked)
        h = self.cross_var_enc(h, sensor_valid)
        h_pooled = masked_pool(h, sensor_valid)
        z_full = self.proj(h_pooled)
        x_recon = self.recon_head(z_full, sensor_ids)

        return {
            "z_core": z_full[:, :self.cfg.d_core],
            "z_context": z_full[:, self.cfg.d_core:],
            "z_full": z_full,
            "x_recon": x_recon,
            "z_future_pred": None,
            "ctx_logits": None,
            "adv_v_logits": None,
            "adv_m_logits": None,
            "z_contrast": None,
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
