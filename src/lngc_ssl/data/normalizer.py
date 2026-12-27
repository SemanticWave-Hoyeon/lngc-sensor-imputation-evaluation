"""Robust scaler with explicit train-fold-only fit (Plan v4.3 §3.5).

The split-aware fit is enforced at the API level: callers pass `train_frames`,
not `all_frames`. A unit test (`tests/test_critical_invariants.py
::test_no_scaler_leakage_*`) verifies that val/test statistics never affect
the saved scaler.

All NaN values are ignored at fit time (median / IQR are NaN-aware). We use
the wider of (IQR, (P95-P5)/3.29) so dual-mode signals (e.g. diesel_foc=0 in
gas mode, ~80 in diesel mode) get a sensible scale instead of IQR≈0.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from . import schema as sch


@dataclass
class RobustScaler:
    cols: list[str]               # canonical column order (must equal NUMERIC_56)
    median: np.ndarray            # (N,)
    scale: np.ndarray             # (N,)
    fit_source: str = ""          # provenance string for debugging

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.median) / self.scale

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.scale + self.median


def fit_scaler(
    train_frames: Dict[str, pd.DataFrame],
    *,
    cols: Sequence[str] = tuple(sch.NUMERIC_56),
    eps: float = 1e-6,
    fit_source: str = "",
) -> RobustScaler:
    """Robust median/IQR fit on the union of train_frames only.

    `train_frames` is `{vessel_name: df_train_subset}`; the caller must have
    already restricted each df to its train rows.
    """
    cols = list(cols)
    arrays = []
    for v, df in train_frames.items():
        present = [c for c in cols if c in df.columns]
        if len(present) != len(cols):
            missing = set(cols) - set(present)
            raise ValueError(f"vessel {v}: missing columns {missing}")
        arrays.append(df[cols].to_numpy(dtype=np.float64, copy=False))
    if not arrays:
        raise ValueError("fit_scaler: no train frames")
    big = np.concatenate(arrays, axis=0)

    median = np.nanmedian(big, axis=0)
    q25 = np.nanpercentile(big, 25, axis=0)
    q75 = np.nanpercentile(big, 75, axis=0)
    iqr = q75 - q25
    p05 = np.nanpercentile(big,  5, axis=0)
    p95 = np.nanpercentile(big, 95, axis=0)
    range_scaled = (p95 - p05) / 3.29
    scale = np.maximum(iqr, range_scaled)
    scale = np.where(scale > eps, scale, 1.0)
    median = np.where(np.isnan(median), 0.0, median)
    return RobustScaler(
        cols=cols,
        median=median.astype(np.float32),
        scale=scale.astype(np.float32),
        fit_source=fit_source or f"train_frames={list(train_frames)}",
    )


def save_scaler(scaler: RobustScaler, path: str | Path) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        p,
        cols=np.array(scaler.cols, dtype=object),
        median=scaler.median,
        scale=scaler.scale,
        fit_source=np.array(scaler.fit_source, dtype=object),
    )


def load_scaler(path: str | Path) -> RobustScaler:
    z = np.load(path, allow_pickle=True)
    return RobustScaler(
        cols=[str(c) for c in z["cols"].tolist()],
        median=z["median"].astype(np.float32),
        scale=z["scale"].astype(np.float32),
        fit_source=str(z["fit_source"]) if "fit_source" in z.files else "",
    )
