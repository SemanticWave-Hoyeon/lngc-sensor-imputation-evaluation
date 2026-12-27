"""Stage 2 — cross-variable attention encoder (Plan v4.3 §5.4).

Channel-Dependent (CD) attention over sensor tokens. Sensor with
``sensor_valid_mask=False`` (e.g. structurally missing in this vessel) is
key-padding-masked out so it contributes nothing to other tokens'
representation.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .transformer_block import TransformerBlock


class CrossVariableEncoder(nn.Module):
    def __init__(self, d_model: int = 256, depth: int = 2, n_heads: int = 8,
                 ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model, n_heads=n_heads,
                ff_dim=d_model * ffn_mult, dropout=dropout,
            )
            for _ in range(depth)
        ])
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, sensor_valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """tokens: [B, D_active, d]; sensor_valid_mask: [B, D_active] bool (True=keep)."""
        kpm = (~sensor_valid_mask) if sensor_valid_mask is not None else None  # bool, True=ignore
        h = tokens
        for blk in self.blocks:
            h = blk(h, key_padding_mask=kpm)
        return self.norm_out(h)


def masked_pool(tokens: torch.Tensor, sensor_valid_mask: torch.Tensor) -> torch.Tensor:
    """Mean over D_active, weighted by sensor_valid_mask.

    tokens: [B, D_active, d]; sensor_valid_mask: [B, D_active] in {0,1}.
    Returns [B, d].
    """
    mask = sensor_valid_mask.to(tokens.dtype).unsqueeze(-1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (tokens * mask).sum(dim=1) / denom
