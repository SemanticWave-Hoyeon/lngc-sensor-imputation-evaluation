"""RV1-9 resolution check: the same 12-h single-tag gaps at sea imputed on 1-min and on 10-min means
(protocol addendum RV1-9). Context 24 h on each side; companions (|r| >= 0.95) hidden; linear, ridge10 and
Chronos-2 with 10 covariates. Up to 5 gaps per vessel and target (seed 1517).

    python -m explore.rv1_resolution <raw export dir> data/u10_windows results_explore/rv1
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline

from .common import CHRONOS2
from .shipdata_windows import FLEETS, build, months

warnings.filterwarnings("ignore")
RAW, D, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
GAP, CTX, K, R_TH, N = 720, 1440, 10, 0.95, 5
TYPES = {"shaft_power": r"/MainEngine1/Shaft/Power$|/Shaft/Power$", "me_fuel_gas": r"/MainEngine\d?/FuelGas/Flow/MassFlow$"}
pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda")
rng = np.random.default_rng(1517)
man = json.loads((D / "manifest.json").read_text())
fleet_of = {v: f for f, F in FLEETS.items() for v in F["vessels"]}


def fill(A):
    return pd.DataFrame(A.T).interpolate(limit_direction="both").to_numpy().T


def impute(X, ti, g, ctx):
    """X (tags, ctx + g + ctx). Returns truth and predictions over the gap."""
    Lc, Gp, Rc = slice(0, ctx), slice(ctx, ctx + g), slice(ctx + g, ctx + g + ctx)
    yl, yg, yr = X[ti, Lc], X[ti, Gp], X[ti, Rc]
    cv = np.r_[yl, yr]; lo, hi = np.nanmin(cv), np.nanmax(cv); wd = hi - lo
    lin = np.interp(np.arange(g), [-1, g], [yl[-1], yr[0]])
    Xc = np.c_[X[:, Lc], X[:, Rc]]; vis = np.isfinite(Xc[ti])
    r = np.zeros(len(X))
    for j in range(len(X)):
        ok = vis & np.isfinite(Xc[j])
        if j != ti and ok.sum() > 20 and np.std(Xc[j, ok]) > 1e-9:
            r[j] = abs(np.corrcoef(Xc[ti, ok], Xc[j, ok])[0, 1])
    r = np.nan_to_num(r); r[(r >= R_TH) | (np.isfinite(X[:, Gp]).mean(1) < 0.95)] = 0
    top = np.argsort(-r)[:K]; top = top[r[top] > 0]
    out = {"linear": lin}
    if len(top) == 0:
        return yg, out
    CL, CG, CR = fill(X[top][:, Lc]), fill(X[top][:, Gp]), fill(X[top][:, Rc])
    A = np.c_[CL, CR].T; y = np.r_[yl, yr]; ok = np.isfinite(A).all(1) & np.isfinite(y)
    mu, sd = A[ok].mean(0), A[ok].std(0) + 1e-12
    Z = (A[ok] - mu) / sd
    beta = np.linalg.solve(Z.T @ Z + 1e-3 * len(Z) * np.eye(len(top)), Z.T @ (y[ok] - y[ok].mean()))
    out["ridge10"] = np.clip(y[ok].mean() + ((CG.T - mu) / sd) @ beta, lo - wd, hi + wd)
    z = lambda B: np.clip((B - mu[:, None]) / sd[:, None], -10, 10).astype(np.float32)
    ylf = pd.Series(yl).interpolate(limit_direction="both").to_numpy(np.float32)
    yrf = pd.Series(yr).interpolate(limit_direction="both").to_numpy(np.float32)

    def one(t, cp, cf):
        dct = {"target": np.ascontiguousarray(t), "past_covariates": {f"c{i}": np.ascontiguousarray(cp[i]) for i in range(len(cp))},
               "future_covariates": {f"c{i}": np.ascontiguousarray(cf[i]) for i in range(len(cf))}}
        _, m = pipe.predict_quantiles([dct], prediction_length=g, quantile_levels=[0.5])
        return m[0].float().cpu().numpy().reshape(-1)[:g]
    f = one(ylf, z(CL), z(CG)); b = one(yrf[::-1], z(CR)[:, ::-1], z(CG)[:, ::-1])[::-1]
    lam = 1.0 - (np.arange(g) + 0.5) / g
    out["chronos2_cov"] = np.clip(lam * f + (1 - lam) * b, lo - wd, hi + wd)
    return yg, out


rows = []
for v, info in man["vessels"].items():
    names = info["channels"]; F = FLEETS[fleet_of[v]]
    M, _ = build(RAW, v, names, months(F["eval"][0], F["eval"][1]))
    M = M[(M.index >= F["eval"][0]) & (M.index < F["eval"][1])]
    X1 = M.to_numpy(np.float64).T
    sog = X1[next(i for i, n in enumerate(names) if re.search(r"/GPS1/Sog$", n))]
    span = CTX + GAP + CTX
    starts = np.arange(0, X1.shape[1] - span, 10)
    rng.shuffle(starts)
    for tname, pat in TYPES.items():
        cand = [i for i, n in enumerate(names) if re.search(pat, n)]
        if not cand:
            continue
        ti = max(cand, key=lambda i: np.nanstd(X1[i])); used = 0
        for s in starts:
            if used >= N:
                break
            y = X1[ti, s:s + span]; sg = sog[s + CTX:s + CTX + GAP]
            if np.isfinite(y).mean() < 0.95 or np.nanmean(sg >= 5) < 0.8 or not np.isfinite(y[[CTX - 1, CTX + GAP]]).all() or np.nanstd(y) < 1e-9:
                continue
            Xs = X1[:, s:s + span]
            X10 = np.nanmean(Xs.reshape(len(Xs), -1, 10), 2)
            if not np.isfinite(X10[ti, [CTX // 10 - 1, (CTX + GAP) // 10]]).all():
                continue
            used += 1
            level = float(np.nanmean(np.abs(np.r_[y[:CTX], y[CTX + GAP:]])))
            for res, Xr, g, ctx in (("1min", Xs, GAP, CTX), ("10min", X10, GAP // 10, CTX // 10)):
                truth, preds = impute(Xr, ti, g, ctx)
                ok = np.isfinite(truth)
                for m, p in preds.items():
                    rows.append({"vessel": v, "target": tname, "start": int(s), "res": res, "method": m,
                                 "mae": float(np.abs(p[ok] - truth[ok]).mean()), "level": level,
                                 "total_err_pct": float(abs(np.sum(p[ok]) - np.sum(truth[ok])) / abs(np.sum(truth[ok])) * 100)})
    print(v, len(rows), flush=True)
    del M, X1
df = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); df.to_parquet(OUT / "resolution.parquet", index=False)
t = df.groupby(["res", "vessel", "method"]).mae.mean().unstack()
for res in ("1min", "10min"):
    x = t.loc[res]
    print(res, {m: round(float(np.exp(np.log(x[m] / x["linear"]).mean())), 3) for m in x.columns if m != "linear"}, "vessels", len(x))
print((df.assign(pct=100 * df.mae / df.level).groupby(["res", "target", "method"]).pct.median().unstack().round(2)))
