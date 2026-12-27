"""Variate tokenizer (Plan v4.3 §5.2).

Inputs are channels-first ``[B, D_active, T]``. We project each variate's
T-step window to a d_model token, add a learnable per-sensor identity
embedding (indexed by GLOBAL sensor ID, so the same Embedding works across
tiers / D_active values), and a learnable missing-mask projection.

**vessel_emb is intentionally removed (Plan §5.2 / review item 2).** Vessel
identity enters the model only through (a) hard-negative bucketing by
vessel/mode/speed/draft and (b) supervised heads on z_context / adversarial
heads on z_core. It is NEVER an input feature.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..data.schema import (
    N_SENSORS_TOTAL,
    SENSOR_METADATA_CARDINALITIES,
    SENSOR_METADATA_FIELDS,
    SENSOR_METADATA_IDS,
)


class VariateTokenizer(nn.Module):
    def __init__(
        self,
        n_sensors_total: int = N_SENSORS_TOTAL,
        T: int = 10,
        d_model: int = 256,
        dropout: float = 0.0,
        use_sensor_metadata: bool = False,
        sensor_metadata_scale: float = 1.0,
    ):
        super().__init__()
        self.n_sensors_total = n_sensors_total
        self.T = T
        self.d_model = d_model
        self.use_sensor_metadata = bool(use_sensor_metadata)
        self.sensor_metadata_scale = float(sensor_metadata_scale)
        self.value_proj = nn.Linear(T, d_model)
        self.sensor_id_emb = nn.Embedding(n_sensors_total, d_model)
        self.missing_emb = nn.Linear(T, d_model)
        self.metadata_embs = nn.ModuleDict()
        if self.use_sensor_metadata:
            for field in SENSOR_METADATA_FIELDS:
                self.register_buffer(
                    f"metadata_{field}_ids",
                    torch.as_tensor(SENSOR_METADATA_IDS[field], dtype=torch.long),
                    persistent=False,
                )
                self.metadata_embs[field] = nn.Embedding(
                    SENSOR_METADATA_CARDINALITIES[field],
                    d_model,
                )
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.value_proj.weight, std=0.02)
        nn.init.zeros_(self.value_proj.bias)
        nn.init.trunc_normal_(self.missing_emb.weight, std=0.02)
        nn.init.zeros_(self.missing_emb.bias)
        nn.init.normal_(self.sensor_id_emb.weight, std=0.02)
        for emb in self.metadata_embs.values():
            nn.init.normal_(emb.weight, std=0.02)

    def _metadata_embedding(self, sensor_ids: torch.Tensor) -> torch.Tensor:
        if not self.use_sensor_metadata:
            raise RuntimeError("sensor metadata embedding is disabled")
        out = None
        for field, emb in self.metadata_embs.items():
            ids_by_sensor = getattr(self, f"metadata_{field}_ids")
            field_ids = ids_by_sensor[sensor_ids]
            val = emb(field_ids)
            out = val if out is None else out + val
        return out / max(len(self.metadata_embs), 1)

    def forward(
        self,
        x: torch.Tensor,                # [B, D_active, T] (NaN already replaced with 0)
        sensor_ids: torch.Tensor,       # [B, D_active] int64 (global IDs ∈ [0, 56))
        missing_mask: torch.Tensor,     # [B, D_active, T] in {0,1}
    ) -> torch.Tensor:
        v = self.value_proj(x)                                    # [B, D_active, d]
        s = self.sensor_id_emb(sensor_ids)                        # [B, D_active, d]
        m = self.missing_emb(missing_mask.to(v.dtype))            # [B, D_active, d]
        token = v + s + m
        if self.use_sensor_metadata:
            token = token + self.sensor_metadata_scale * self._metadata_embedding(sensor_ids)
        return self.dropout(token)                                # [B, D_active, d]
