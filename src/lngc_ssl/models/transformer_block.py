"""Common pre-LN Transformer block with flash-attn package fallback to SDPA.

Used by both CrossVariableEncoder (sensor-token attention) and TemporalEncoderT60
(time-token attention). On CUDA bf16/fp16, we try the installed external
flash-attn kernels first, then fall back to PyTorch SDPA.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.attn import flash_attention


class _MHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_dropout = attn_dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out = nn.Linear(d_model, d_model, bias=True)
        nn.init.xavier_uniform_(self.qkv.weight); nn.init.zeros_(self.qkv.bias)
        nn.init.xavier_uniform_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, S, d]; key_padding_mask: [B, S] bool — True = ignore (pad/missing)."""
        B, S, _ = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                           # [B, H, S, Dh]
        if key_padding_mask is not None:
            keep = ~key_padding_mask                                # [B, S] True = participate
            sdpa_mask = keep[:, None, None, :]                      # [B, 1, 1, S]
        else:
            sdpa_mask = None
        dropout_p = self.attn_dropout if self.training else 0.0
        out = flash_attention(
            q, k, v,
            key_padding_mask=key_padding_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        if out is None:
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=sdpa_mask,
                dropout_p=dropout_p,
                is_causal=False,
            )
        out = out.transpose(1, 2).reshape(B, S, -1)
        return self.out(out)


class _FFN(nn.Module):
    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.1):
        super().__init__()
        h = d_model * mult
        self.fc1 = nn.Linear(d_model, h)
        self.fc2 = nn.Linear(h, d_model)
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.fc1.weight); nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: Optional[int] = None,
                 dropout: float = 0.1, attn_dropout: float = 0.0):
        super().__init__()
        if ff_dim is None:
            ff_dim = d_model * 4
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _MHA(d_model, n_heads, attn_dropout=attn_dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _FFN(d_model, mult=ff_dim // d_model, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), key_padding_mask=key_padding_mask))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x
