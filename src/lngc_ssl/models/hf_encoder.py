"""HuggingFace-backed sequence encoder wrappers.

The project keeps the tokenizer, pooling, and SSL heads domain-specific, but
can delegate Transformer encoder blocks to huggingface.co/transformers.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class HFTransformerEncoder(nn.Module):
    """BERT encoder used as a generic token-sequence Transformer.

    Inputs are already embedded sensor/time tokens, so this wrapper uses
    ``BertEncoder`` directly rather than ``BertModel`` with word embeddings.
    """

    def __init__(
        self,
        d_model: int = 256,
        depth: int = 2,
        n_heads: int = 8,
        ffn_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        try:
            from transformers import BertConfig
            from transformers.models.bert.modeling_bert import BertEncoder
        except Exception as e:  # pragma: no cover - exercised in env smoke.
            raise ImportError(
                "HFTransformerEncoder requires the `transformers` package. "
                "Install from huggingface.co/transformers."
            ) from e

        self.config = BertConfig(
            hidden_size=int(d_model),
            num_hidden_layers=int(depth),
            num_attention_heads=int(n_heads),
            intermediate_size=int(d_model) * int(ffn_mult),
            hidden_dropout_prob=float(dropout),
            attention_probs_dropout_prob=float(dropout),
            hidden_act="gelu",
            layer_norm_eps=1.0e-5,
            is_decoder=False,
            add_cross_attention=False,
        )
        # transformers 4.57 requires this field before constructing BertLayer.
        self.config._attn_implementation = "sdpa"
        self.encoder = BertEncoder(self.config)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self,
        tokens: torch.Tensor,
        sensor_valid_mask: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """tokens: [B, S, d]; sensor_valid_mask: [B, S] bool, True=keep.

        attention_bias is an optional additive attention logit bias with shape
        [B, 1, S, S] or [1, 1, S, S]. It can be used for metadata relation
        hints while still delegating the encoder blocks to HuggingFace.
        """
        attention_mask = None
        if sensor_valid_mask is not None:
            keep = sensor_valid_mask.to(dtype=tokens.dtype)
            attention_mask = (1.0 - keep[:, None, None, :]) * torch.finfo(tokens.dtype).min
        if attention_bias is not None:
            bias = attention_bias.to(dtype=tokens.dtype, device=tokens.device)
            attention_mask = bias if attention_mask is None else attention_mask + bias
        out = self.encoder(
            tokens,
            attention_mask=attention_mask,
            return_dict=True,
        )
        return self.norm_out(out.last_hidden_state)
