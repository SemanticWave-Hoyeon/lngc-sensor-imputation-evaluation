"""Stage 1 — per-variable temporal projector (Plan v4.3 §5.3).

For T ≤ 12 (PoC default T=10) a residual MLP is enough — there isn't enough
temporal extent to justify self-attention. For the T=60 sanity run we swap
in a real temporal Transformer that attends over time tokens per variable.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .transformer_block import TransformerBlock


class TemporalProjector(nn.Module):
    """T ≤ 12: pre-LN residual MLP per variate token (no time attention)."""

    def __init__(self, d_model: int = 256, depth: int = 2, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.drops = nn.ModuleList()
        h = d_model * ffn_mult
        for _ in range(depth):
            self.norms.append(nn.LayerNorm(d_model))
            self.blocks.append(nn.Sequential(
                nn.Linear(d_model, h),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h, d_model),
            ))
            self.drops.append(nn.Dropout(dropout))
        for blk in self.blocks:
            for layer in blk:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, D_active, d_model]
        h = tokens
        for norm, blk, drop in zip(self.norms, self.blocks, self.drops):
            h = h + drop(blk(norm(h)))
        return h


class TemporalEncoderT60(nn.Module):
    """T ≥ 60: real temporal Transformer over time-token sequence per variable.

    NOTE: this path expects the *raw* (B, D_active, T) value tensor, not the
    pre-tokenized variate tokens. M1.encode wires this conditionally.
    """

    def __init__(self, d_model: int = 256, depth: int = 2, n_heads: int = 4,
                 T: int = 60, dropout: float = 0.1):
        super().__init__()
        self.T = T
        self.time_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Embedding(T, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim=d_model * 4, dropout=dropout)
            for _ in range(depth)
        ])
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.xavier_uniform_(self.time_proj.weight); nn.init.zeros_(self.time_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, D_active, T] → [B, D_active, d_model] (mean-pooled over time)."""
        B, D, T = x.shape
        if T != self.T:
            raise ValueError(f"TemporalEncoderT60 was built for T={self.T}, got {T}")
        h = self.time_proj(x.unsqueeze(-1))                        # [B, D, T, d]
        h = h + self.pos_emb(torch.arange(T, device=x.device))
        h = h.reshape(B * D, T, -1)
        for blk in self.blocks:
            h = blk(h)
        h = h.mean(dim=1)                                          # [B*D, d]
        return h.reshape(B, D, -1)
