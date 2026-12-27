"""Projection / reconstruction / future / context / adversarial / contrastive heads (Plan v4.3 §5.6–5.11)."""
from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schema import N_SENSORS_TOTAL
from .grl import grad_reverse


class ProjectionHeads(nn.Module):
    """Plan §5.6 — split pooled vector into z_core and z_context."""

    def __init__(self, d_model: int = 256, d_core: int = 128, d_context: int = 64):
        super().__init__()
        self.proj_core = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_core),
        )
        self.proj_context = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_context),
        )

    def forward(self, h: torch.Tensor):
        return self.proj_core(h), self.proj_context(h)


class ReconstructionHead(nn.Module):
    """Plan §5.7 — per-sensor decoder, indexed by GLOBAL sensor ID.

    Implements N_SENSORS_TOTAL separate Linear(d_full, T). At forward we
    gather the rows corresponding to each batch's `active_sensor_ids`. This
    lets us decode any subset (Tier 3 / 3-strict) without rebuilding the
    head, while keeping per-sensor scale freedom.

    We pack the heads as a single (N_SENSORS_TOTAL, d_full, T) parameter so
    forward is a single einsum (BLAS-friendly).
    """

    def __init__(self, d_full: int = 192, n_sensors_total: int = N_SENSORS_TOTAL, T: int = 10):
        super().__init__()
        self.n_sensors_total = n_sensors_total
        self.T = T
        self.weight = nn.Parameter(torch.empty(n_sensors_total, d_full, T))
        self.bias = nn.Parameter(torch.zeros(n_sensors_total, T))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, z_full: torch.Tensor, active_sensor_ids: torch.Tensor) -> torch.Tensor:
        """z_full: [B, d_full]; active_sensor_ids: [B, D_active] int64.
        Returns: [B, D_active, T]."""
        # Gather per-batch weight rows: [B, D_active, d_full, T]
        W = self.weight[active_sensor_ids]
        b = self.bias[active_sensor_ids]
        # einsum: for each (b, d_active) compute z_full[b] @ W[b, d_active]
        out = torch.einsum("bd,bndt->bnt", z_full, W) + b
        return out


class SummaryPreservationHead(nn.Module):
    """Per-sensor window summary decoder.

    experimental slot-pooling+ uses this as a weak auxiliary target so the pooled embedding keeps
    simple raw-state statistics instead of optimizing only masked
    reconstruction and context losses.
    """

    def __init__(
        self,
        d_full: int = 192,
        n_sensors_total: int = N_SENSORS_TOTAL,
        n_stats: int = 4,
    ):
        super().__init__()
        self.n_sensors_total = n_sensors_total
        self.n_stats = n_stats
        self.weight = nn.Parameter(torch.empty(n_sensors_total, d_full, n_stats))
        self.bias = nn.Parameter(torch.zeros(n_sensors_total, n_stats))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, z_full: torch.Tensor, active_sensor_ids: torch.Tensor) -> torch.Tensor:
        """z_full: [B, d_full]; active_sensor_ids: [B, D_active].

        Returns [B, D_active, n_stats] in the active sensor order.
        """
        W = self.weight[active_sensor_ids]
        b = self.bias[active_sensor_ids]
        return torch.einsum("bd,bnds->bns", z_full, W) + b


class FuturePredictor(nn.Module):
    """Plan §5.8 — JEPA-style: predict z_core of an explicit future window."""

    def __init__(self, d_core: int = 128):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(d_core, d_core), nn.GELU(),
            nn.Linear(d_core, d_core),
        )

    def forward(self, z_core_t: torch.Tensor) -> torch.Tensor:
        return self.predictor(z_core_t)


class ContextHead(nn.Module):
    """Plan §5.9 — z_context → mode/vessel classifiers (NORMAL prediction).
    Labels (BOOLEAN_5 / CATEGORICAL_MODE) are NEVER inputs (review item 2)."""

    def __init__(self, d_context: int = 64,
                 n_vessels: int = 5, n_vessel_states: int = 4,
                 n_me_modes: int = 6, n_ge_modes: int = 5):
        # n_*_modes are upper bounds — actual class counts can be smaller; the
        # extra rows just stay unused. Defaults follow the dataset's mode vocabularies.
        super().__init__()
        self.heads = nn.ModuleDict({
            "vessel": nn.Linear(d_context, n_vessels),
            "vessel_state": nn.Linear(d_context, n_vessel_states),
            "me_mode": nn.Linear(d_context, n_me_modes),
            "ge12_mode": nn.Linear(d_context, n_ge_modes),
            "ge34_mode": nn.Linear(d_context, n_ge_modes),
        })

    def forward(self, z_context: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {k: head(z_context) for k, head in self.heads.items()}


class AdversarialContextHead(nn.Module):
    """Plan §5.10 — z_core → mode/vessel via gradient reversal.

    Goal: SUPPRESS vessel/mode info in z_core (relative to z_context). Per
    Plan §5.10, the goal is NOT 0; it is "relatively lower than in z_context".
    `lambda_adv` is ramped 0→1 over 20k steps externally.
    """

    def __init__(self, d_core: int = 128, n_vessels: int = 5, n_modes: int = 6):
        super().__init__()
        self.vessel_adv = nn.Sequential(
            nn.Linear(d_core, d_core), nn.GELU(),
            nn.Linear(d_core, n_vessels),
        )
        self.mode_adv = nn.Sequential(
            nn.Linear(d_core, d_core), nn.GELU(),
            nn.Linear(d_core, n_modes),
        )

    def forward(self, z_core: torch.Tensor, lambda_: float):
        z_rev = grad_reverse(z_core, lambda_)
        return self.vessel_adv(z_rev), self.mode_adv(z_rev)


class ContrastiveHead(nn.Module):
    """Plan §5.11 — InfoNCE projection on z_core (L2-normalized output)."""

    def __init__(self, d_core: int = 128, d_proj: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_core, d_core), nn.GELU(),
            nn.Linear(d_core, d_proj),
        )

    def forward(self, z_core: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(z_core), dim=-1)
