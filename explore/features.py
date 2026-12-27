"""Common evaluation input (plan P0-3).

Every model — SSL probe, raw Ridge/logistic, XGBoost, TCN, fine-tuning and
scratch — reads its windows through `FoldData.windows()`, so values, the
pointwise missing mask and the sensor-valid flags are identical across models.
Scaling replicates `LNGCWindowDataset`: robust train-only scaler, clip ±10,
NaN -> 0 with an explicit missing mask.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .common import fold_dir, protocol
from lngc_ssl.data import schema as sch
from lngc_ssl.data.normalizer import load_scaler



class FoldData:
    def __init__(self, fold: str, scaler_path: Optional[str] = None):
        P = protocol()
        self.fold = fold
        self.T = int(P["data"]["window_T"])
        self.valid_ratio = float(P["data"]["sensor_valid_ratio"])
        clip = float(P["data"]["clip_abs_after_scaling"])
        d = fold_dir(fold)
        self.anchors = pd.read_parquet(d / "anchors.parquet")
        scaler = load_scaler(scaler_path or (d / "scaler.npz"))
        self.x: Dict[int, np.ndarray] = {}
        self.valid: Dict[int, np.ndarray] = {}
        for v in P["data"]["vessels"]:
            df = pd.read_parquet(d / f"{v}.parquet")
            raw = df[list(sch.NUMERIC_55)].to_numpy(np.float32)
            ok = np.isfinite(raw)
            xn = (raw - scaler.median.astype(np.float32)) / scaler.scale.astype(np.float32)
            np.clip(xn, -clip, clip, out=xn)
            xn[~ok] = 0.0
            vid = sch.VESSEL_TO_ID[v]
            self.x[vid] = xn
            self.valid[vid] = ok

    # ------------------------------------------------------------ windows
    def windows(self, rows: np.ndarray, channels: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return x (N,D,T) float32, miss (N,D,T) uint8, sensor_valid (N,D) bool, in `rows` order."""
        cols = np.array([sch.SENSOR_NAME_TO_ID[c] for c in channels])
        A = self.anchors
        N, D, T = len(rows), len(cols), self.T
        x = np.empty((N, D, T), np.float32)
        miss = np.empty((N, D, T), np.uint8)
        vids = A["vessel_id"].to_numpy()[rows]
        starts = A["start"].to_numpy()[rows]
        ar = np.arange(T)
        for vid in np.unique(vids):
            sel = np.where(vids == vid)[0]
            for chunk in np.array_split(sel, max(1, len(sel) // 200_000 + 1)):
                ii = starts[chunk][:, None] + ar[None, :]          # (n,T)
                xv = self.x[int(vid)][ii][:, :, cols]              # (n,T,D)
                ok = self.valid[int(vid)][ii][:, :, cols]
                x[chunk] = xv.transpose(0, 2, 1)
                miss[chunk] = (~ok).transpose(0, 2, 1)
        thr = int(np.ceil(self.valid_ratio * T))
        sval = (T - miss.sum(axis=2)) >= thr
        return x, miss, sval

    def flat(self, rows: np.ndarray, channels: List[str]) -> np.ndarray:
        """Raw-baseline design matrix: 10xD values + 10xD missing mask + D sensor-valid flags."""
        x, miss, sval = self.windows(rows, channels)
        N = len(rows)
        return np.concatenate([x.reshape(N, -1), miss.reshape(N, -1).astype(np.float32),
                               sval.astype(np.float32)], axis=1)

    # -------------------------------------------------------------- tasks
    def task_rows(self, task: str, split: int, vessels=None) -> np.ndarray:
        """Label-observed anchor rows of `split` for `task` (optionally restricted to vessel ids)."""
        A = self.anchors
        m = (A["split"].to_numpy() == split) & A[f"obs_{task}"].to_numpy()
        if vessels is not None:
            m &= np.isin(A["vessel_id"].to_numpy(), list(vessels))
        return np.where(m)[0]

    def y(self, task: str, rows: np.ndarray) -> np.ndarray:
        return self.anchors[f"y_{task}"].to_numpy()[rows]

    def keys(self, rows: np.ndarray) -> pd.DataFrame:
        A = self.anchors.iloc[rows]
        return pd.DataFrame({
            "row": rows,
            "split": A["split"].to_numpy(),
            "vessel_id": A["vessel_id"].to_numpy(),
            "ts_last": A["ts_last"].to_numpy(),
        })
