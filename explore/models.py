"""Model families for screening with label-block-internal validation (protocol `selection`).

Every fitter receives the label block split into a time-ordered fit part and an
internal-validation part (last 20% of each vessel's block). Hyperparameters are
chosen on the internal part only, then the model is refit on the whole block.

Feature conventions
  ridge/logistic on raw input : zero-filled values + missing mask + sensor-valid flags
  XGBoost on raw input        : values with NaN for missing + sensor-valid flags
  SSL probe                   : 192-d frozen embedding
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .common import protocol
from .metrics import better, selection_score, task_kind


def internal_split(vessel: np.ndarray, ts: np.ndarray, frac: float) -> Tuple[np.ndarray, np.ndarray]:
    """Boolean masks (fit, internal-val): last `frac` of each vessel's rows by time is internal-val."""
    iv = np.zeros(len(vessel), bool)
    for v in np.unique(vessel):
        idx = np.where(vessel == v)[0]
        if len(idx) < 5:
            continue
        order = idx[np.argsort(ts[idx], kind="stable")]
        k = max(1, int(round(frac * len(order))))
        iv[order[len(order) - k:]] = True
    return ~iv, iv


def selection_folds(vessel: np.ndarray, ts: np.ndarray, mode: str = "time") -> List[Tuple[np.ndarray, np.ndarray]]:
    """Validation folds inside the label block.

    time   : one fold, the last `internal_val_fraction` of each vessel's block (protocol default)
    vessel : leave-one-vessel-out over the vessels in the block (interim review R01/M1). Each
             vessel's block lies at a different time and operating state, so this catches the
             extrapolation that an adjacent-in-time slice misses."""
    if mode == "time":
        return [internal_split(vessel, ts, float(protocol()["selection"]["internal_val_fraction"]))]
    vs = [v for v in np.unique(vessel) if (vessel == v).sum() >= 5]
    if len(vs) < 2:
        return [internal_split(vessel, ts, float(protocol()["selection"]["internal_val_fraction"]))]
    return [(vessel != v, vessel == v) for v in vs]


def _nanmean(xs: List[float]) -> float:
    a = np.array(xs, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def _argbest(task: str, scores: List[float]) -> int:
    best = None
    for i, s in enumerate(scores):
        if best is None or better(task, s, scores[best]):
            best = i
    if best is None or not np.isfinite(scores[best]):
        return len(scores) // 2                          # protocol fallback: middle of grid
    return int(best)


def _proba_full(task: str, model, X: np.ndarray, classes: np.ndarray) -> np.ndarray:
    K = 4 if task_kind(task) == "multiclass" else 2
    pr = model.predict_proba(X)
    out = np.zeros((len(X), K), np.float32)
    for j, c in enumerate(classes):
        out[:, int(c)] = pr[:, j]
    return out


class Fitted:
    """Uniform predict() for every family; proba is None for regression."""

    def __init__(self, task, model, scaler=None, classes=None, info=None):
        self.task, self.model, self.scaler, self.classes = task, model, scaler, classes
        self.info = info or {}

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        Xs = self.scaler.transform(X) if self.scaler is not None else X
        if task_kind(self.task) == "regression":
            return self.model.predict(Xs).astype(np.float32), None
        pr = _proba_full(self.task, self.model, Xs, self.classes)
        return pr.argmax(1), pr


def _score(task, fitted: Fitted, X, y, v) -> float:
    pred, pr = fitted.predict(X)
    return selection_score(task, y, pred, v, None if pr is None or task_kind(task) != "binary" else pr[:, 1])


# ------------------------------------------------------------------ linear
class IsoScaler:
    """Centre each feature and divide by ONE global standard deviation.

    Per-feature standardisation inflates channels that are nearly constant inside
    a short label block and makes Ridge extrapolate wildly on later data. Raw
    inputs are already robust-scaled to a common unit, so an isotropic scale keeps
    their relative magnitudes; the same transform is used for embeddings."""

    def fit(self, X):
        self.mean_ = X.mean(0)
        self.scale_ = float(np.sqrt(((X - self.mean_) ** 2).mean())) or 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_


def fit_linear(task: str, X: np.ndarray, y: np.ndarray, vessel: np.ndarray, ts: np.ndarray,
               selection: str = "time") -> Fitted:
    from sklearn.linear_model import LogisticRegression, Ridge
    S = protocol()["selection"]
    k = task_kind(task)
    grid = S["ridge_alpha"] if k == "regression" else S["logreg_C"]

    def make(g):
        if k == "regression":
            return Ridge(alpha=float(g))
        return LogisticRegression(C=float(g), class_weight="balanced", max_iter=300, tol=1e-4)

    per_cfg: List[List[float]] = [[] for _ in grid]
    for fit, iv in selection_folds(vessel, ts, selection):
        if not (iv.any() and fit.sum() >= 5 and (k == "regression" or len(np.unique(y[fit])) >= 2)):
            continue
        sc = IsoScaler().fit(X[fit])
        Xf, Xi = sc.transform(X[fit]), sc.transform(X[iv])
        for i, g in enumerate(grid):
            m = make(g).fit(Xf, y[fit])
            f = Fitted(task, m, None, getattr(m, "classes_", None))
            per_cfg[i].append(_score(task, f, Xi, y[iv], vessel[iv]))
    scores = [_nanmean(x) for x in per_cfg]
    b = _argbest(task, scores)
    sc = IsoScaler().fit(X)
    m = make(grid[b]).fit(sc.transform(X), y)
    return Fitted(task, m, sc, getattr(m, "classes_", None),
                  info={"family": "linear", "selection": selection, "hp": float(grid[b]),
                        "internal_scores": scores})


# --------------------------------------------------------------------- xgb
def xgb_configs() -> List[Dict]:
    g = protocol()["selection"]["xgb"]
    rng = np.random.default_rng(int(g["seed"]))
    sp = g["space"]
    return [{k: sp[k][int(rng.integers(len(sp[k])))] for k in sp} for _ in range(int(g["n_configs"]))]


def fit_xgb(task: str, X: np.ndarray, y: np.ndarray, vessel: np.ndarray, ts: np.ndarray,
            device: str = None, selection: str = "time") -> Fitted:
    import os
    import xgboost as xgb
    device = device or os.environ.get("EXPLORE_XGB_DEVICE", "cuda")
    S = protocol()["selection"]; g = S["xgb"]
    k = task_kind(task)
    classes = np.unique(y) if k != "regression" else None
    lab = {int(c): i for i, c in enumerate(classes)} if classes is not None else None

    def enc(yy):
        return np.array([lab.get(int(c), -1) for c in yy]) if lab else yy

    def weights(yy):
        if k == "regression":
            return None
        e = enc(yy); w = np.ones(len(e), np.float32)
        for c in np.unique(e):
            w[e == c] = len(e) / (len(np.unique(e)) * (e == c).sum())
        return w

    def make(cfg, n_est, early):
        common = dict(n_estimators=int(n_est), tree_method="hist", device=device, n_jobs=8, random_state=0,
                      **cfg)
        if early:
            common["early_stopping_rounds"] = int(g["early_stopping_rounds"])
        if k == "regression":
            return xgb.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)
        # a multiclass task whose label block holds only two classes is fitted as binary:
        # multi:softprob needs num_class >= 3 here and fails on two-class blocks
        if k == "binary" or len(classes) == 2:
            return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
        return xgb.XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", **common)

    cfgs = xgb_configs()
    folds = selection_folds(vessel, ts, selection)
    per_s: List[List[float]] = [[] for _ in cfgs]
    per_it: List[List[int]] = [[] for _ in cfgs]
    for fit, iv in folds:
        ok_iv = iv.any() and fit.sum() >= 5 and (k == "regression" or len(np.unique(y[fit])) == len(classes))
        if not ok_iv:
            continue
        keep = enc(y[iv]) >= 0 if lab else np.ones(iv.sum(), bool)
        for i, cfg in enumerate(cfgs):
            m = make(cfg, g["n_estimators"], True)
            m.fit(X[fit], enc(y[fit]), sample_weight=weights(y[fit]),
                  eval_set=[(X[iv][keep], enc(y[iv])[keep])], verbose=False)
            f = Fitted(task, m, None, classes)
            per_s[i].append(_score(task, f, X[iv], y[iv], vessel[iv]))
            per_it[i].append(int(getattr(m, "best_iteration", g["n_estimators"] - 1)) + 1)
    scores = [_nanmean(x) for x in per_s]
    iters = [int(np.median(x)) if x else int(g["n_estimators"]) // 4 for x in per_it]
    b = _argbest(task, scores)
    m = make(cfgs[b], max(10, iters[b]), False)
    m.fit(X, enc(y), sample_weight=weights(y), verbose=False)
    return Fitted(task, m, None, classes,
                  info={"family": "xgb", "selection": selection, "hp": cfgs[b], "n_estimators": max(10, iters[b]),
                        "internal_scores": scores})


class _Const:
    def __init__(self, task, y):
        self.k = task_kind(task)
        if self.k == "regression":
            self.mu = float(np.mean(y))
        else:
            self.classes_ = np.unique(y)
            self.prior = np.array([(y == c).mean() for c in self.classes_])

    def predict(self, X):
        return np.full(len(X), self.mu, np.float32)

    def predict_proba(self, X):
        return np.tile(self.prior, (len(X), 1))


def fit_const(task: str, y: np.ndarray) -> Fitted:
    """Floor baseline: block mean (regression) or block class prior (classification)."""
    m = _Const(task, y)
    return Fitted(task, m, None, getattr(m, "classes_", None), info={"family": "const"})


def train_estimable(task: str, y: np.ndarray) -> Optional[str]:
    k = task_kind(task)
    if len(y) < 20:
        return f"only {len(y)} labelled windows"
    if k == "multiclass" and len(np.unique(y)) < 2:
        return "fewer than two T3 classes in the label block"
    if k == "binary" and int((y == 1).sum()) < 5:
        return f"{int((y == 1).sum())} T4 positives in the label block (<5)"
    return None


def raw_xgb_features(x: np.ndarray, miss: np.ndarray, sval: np.ndarray) -> np.ndarray:
    v = np.where(miss.astype(bool), np.nan, x).reshape(len(x), -1)
    return np.concatenate([v, sval.astype(np.float32)], 1).astype(np.float32)


def raw_linear_features(x: np.ndarray, miss: np.ndarray, sval: np.ndarray) -> np.ndarray:
    N = len(x)
    return np.concatenate([x.reshape(N, -1), miss.reshape(N, -1).astype(np.float32),
                           sval.astype(np.float32)], 1).astype(np.float32)
