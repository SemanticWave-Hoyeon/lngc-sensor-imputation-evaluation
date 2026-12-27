"""Per-vessel metrics, selection scores and estimability for screening."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, f1_score, mean_absolute_error, r2_score,
    roc_auc_score,
)


KIND = {"T1": "regression", "T2": "regression", "T5": "regression", "TME": "regression",
        "T3": "multiclass", "T4": "binary",
        "VS": "multiclass", "LD": "multiclass"}           # P1 long-context pilot tasks
# Estimability on an evaluation set (per vessel).
ESTIM = {"T3_min_class_windows": 30, "T3_min_classes": 2, "T4_min_positive_windows": 10}


def task_kind(task: str) -> str:
    return KIND[task]


def higher_is_better(task: str) -> bool:
    return KIND[task] != "regression"


def selection_score(task: str, y: np.ndarray, pred: np.ndarray, vessel: np.ndarray,
                    proba: Optional[np.ndarray] = None) -> float:
    """Validation-only, vessel-equal score. Regression: mean RMSE (lower better).
    Multiclass: mean balanced accuracy. Binary: mean AUPRC over vessels with positives.
    Returns nan if nothing is estimable."""
    k = KIND[task]
    vals = []
    for v in np.unique(vessel):
        m = vessel == v
        if k == "regression":
            vals.append(float(np.sqrt(np.mean((y[m] - pred[m]) ** 2))))
        elif k == "multiclass":
            if len(np.unique(y[m])) >= 2:
                vals.append(float(balanced_accuracy_score(y[m], pred[m])))
        else:
            if (y[m] == 1).sum() > 0 and (y[m] == 0).sum() > 0:
                vals.append(float(average_precision_score(y[m], proba[m])))
    return float(np.mean(vals)) if vals else float("nan")


def better(task: str, a: float, b: float) -> bool:
    if not np.isfinite(a):
        return False
    if not np.isfinite(b):
        return True
    return a > b if higher_is_better(task) else a < b


def vessel_metrics(task: str, df: pd.DataFrame) -> pd.DataFrame:
    """df columns: vessel_id, y_true, y_pred, [p_1 or p_0..p_3]. One row per vessel (+ pooled)."""
    P = ESTIM
    k = KIND[task]
    rows = []
    groups = list(df.groupby("vessel_id")) + [("pooled", df)]
    for v, g in groups:
        rec: Dict[str, object] = {"vessel_id": v, "n": int(len(g))}
        y = g["y_true"].to_numpy(); p = g["y_pred"].to_numpy()
        if k == "regression":
            rec.update(rmse=float(np.sqrt(np.mean((y - p) ** 2))), mae=float(mean_absolute_error(y, p)),
                       r2=float(r2_score(y, p)) if len(y) > 1 else np.nan, estimable=True)
        elif k == "multiclass":
            counts = pd.Series(y).value_counts()
            keep = counts[counts >= P["T3_min_class_windows"]].index.to_numpy()
            m = np.isin(y, keep)
            rec["classes_present"] = int(len(keep))
            rec["estimable"] = bool(len(keep) >= P["T3_min_classes"])
            if rec["estimable"]:
                rec["balanced_acc"] = float(balanced_accuracy_score(y[m], p[m]))
                rec["macro_f1"] = float(f1_score(y[m], p[m], average="macro", zero_division=0))
            else:
                rec["balanced_acc"] = np.nan; rec["macro_f1"] = np.nan
        else:
            pos = int((y == 1).sum())
            rec["positives"] = pos
            rec["estimable"] = bool(pos >= P["T4_min_positive_windows"] and (y == 0).sum() > 0)
            proba = g["p_1"].to_numpy()
            rec["auprc"] = float(average_precision_score(y, proba)) if rec["estimable"] else np.nan
            rec["auroc"] = float(roc_auc_score(y, proba)) if rec["estimable"] else np.nan
            rec["balanced_acc"] = float(balanced_accuracy_score(y, p)) if rec["estimable"] else np.nan
            rec["positive_rate"] = float(pos / max(1, len(y)))
        rows.append(rec)
    return pd.DataFrame(rows)


PRIMARY = {"T1": "rmse", "T2": "rmse", "T5": "rmse", "TME": "rmse", "T3": "balanced_acc", "T4": "auprc",
           "VS": "balanced_acc", "LD": "balanced_acc"}


def block_metrics(task: str, df: pd.DataFrame, n_blocks: int = 5) -> pd.DataFrame:
    """Descriptive vessel x time-block heterogeneity (5 contiguous blocks per vessel)."""
    out = []
    for v, g in df.groupby("vessel_id"):
        g = g.sort_values("ts_last")
        for b, part in enumerate(np.array_split(np.arange(len(g)), n_blocks)):
            sub = g.iloc[part]
            vm = vessel_metrics(task, sub.assign(vessel_id=v)).iloc[0].to_dict()
            vm.update(vessel_id=v, block=b)
            out.append(vm)
    return pd.DataFrame(out)
