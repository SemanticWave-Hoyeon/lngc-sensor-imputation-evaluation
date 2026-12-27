"""R15: long gaps of 24 h, 48 h, 72 h and one week by operating state (protocol addendum R15).

Raw export of the Beta and Gamma vessels (evaluation periods only) -> 10-min mean grids. Gap state from speed
over ground over the gap: sea, port or transition. Scenario A, whole-logger outage: linear, context mean,
univariate Chronos-2. Scenario B, single-tag failure with other tags visible: linear, ridge on 10 correlated
tags, Chronos-2 with the same 10 covariates.

    python explore/r15_long_gaps.py <raw export dir> data/u10_windows results_explore
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline  # import before the experiment modules (avoids a torch crash on macOS)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from explore.common import CHRONOS2  # noqa: E402
from explore.shipdata_windows import FLEETS, build, months  # noqa: E402

RAW, D, R = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
STEP = 10                                                     # minutes per step
import os
LENGTHS = {"24h": 144, "48h": 288, "72h": 432, "1week": 1008}
if os.environ.get("R15_SHORT"):
    LENGTHS = {"3h": 18, "6h": 36, "12h": 72}
MIN_CTX = 144 if os.environ.get("R15_SHORT") else 0
MAX_CTX = 1008
N_PER_CELL, K, R_TH = 5, 10, 0.95
TYPES = {"shaft_power": r"/MainEngine1/Shaft/Power$|/Shaft/Power$",
         "me_fuel_gas": r"/MainEngine1/FuelGas/Flow/MassFlow$|/MainEngine\d?/FuelGas/Flow/MassFlow$",
         "generator_power": r"/GeneratorEngine\d/Power$|/DieselGenerator\d/Power$",
         "sog": r"/GPS1/Sog$"}
man = json.loads((D / "manifest.json").read_text())
fleet_of = {v: f for f, F in FLEETS.items() for v in F["vessels"]}
DEVICE = os.environ.get("R15_DEVICE", "cpu")
pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map=DEVICE)
rng = np.random.default_rng(1516 if os.environ.get("R15_SHORT") else 1515)
out = R / os.environ.get("R15_OUT", "r15"); out.mkdir(exist_ok=True)    # RV1-9 rerun writes to rv1 with extra columns


def c2(target_left, target_right, cov_left, cov_gap, cov_right, g):
    """Forward forecast from the left context and time-reversed backward forecast from the right, blended."""
    def one(t, cp, cf):
        d = {"target": t.astype(np.float32)}
        if cp is not None:
            d["past_covariates"] = {f"c{i}": cp[i].astype(np.float32) for i in range(len(cp))}
            d["future_covariates"] = {f"c{i}": cf[i].astype(np.float32) for i in range(len(cf))}
        _, m = pipe.predict_quantiles([d], prediction_length=g, quantile_levels=[0.5])
        return m[0].float().cpu().numpy().reshape(-1)[:g]
    f = one(target_left, cov_left, cov_gap)
    b = one(target_right[::-1].copy(), None if cov_right is None else cov_right[:, ::-1].copy(),
            None if cov_gap is None else cov_gap[:, ::-1].copy())[::-1]
    lam = 1.0 - (np.arange(g) + 0.5) / g
    return lam * f + (1 - lam) * b


def zfit(y, Xc):
    """ridge of y on standardised Xc (lambda = 1e-3 n), returns predictor"""
    mu, sd = np.nanmean(Xc, 1, keepdims=True), np.nanstd(Xc, 1, keepdims=True) + 1e-9
    Z = ((Xc - mu) / sd).T; ok = np.isfinite(Z).all(1) & np.isfinite(y)
    Z, yy = Z[ok], y[ok]; ym = yy.mean()
    beta = np.linalg.solve(Z.T @ Z + 1e-3 * len(yy) * np.eye(Z.shape[1]), Z.T @ (yy - ym))
    return lambda X: ym + (((X - mu) / sd).T @ beta)


rows = []
t0 = time.time()
for v, info in man["vessels"].items():
    names = info["channels"]
    F = FLEETS[fleet_of[v]]
    M, _ = build(RAW, v, names, months(F["eval"][0], F["eval"][1]))
    M = M[(M.index >= F["eval"][0]) & (M.index < F["eval"][1])]
    G = M.resample(f"{STEP}min").mean()
    del M
    X = G.to_numpy(np.float64).T                              # tags x steps
    sog_i = next((i for i, n in enumerate(names) if re.search(TYPES["sog"], n)), None)
    if sog_i is None:
        continue
    sog = X[sog_i]
    targets = {}
    for t, pat in TYPES.items():
        cand = [i for i, n in enumerate(names) if re.search(pat, n)]
        if cand:
            targets[t] = max(cand, key=lambda i: np.nanstd(X[i]))   # the most active tag of the type
    for lab, g in LENGTHS.items():
        ctx = min(max(g, MIN_CTX), MAX_CTX)
        starts = np.arange(ctx, X.shape[1] - g - ctx)
        if len(starts) == 0:
            continue
        sea = np.array([np.nanmean(sog[s:s + g] >= 5) for s in starts])
        port = np.array([np.nanmean(sog[s:s + g] < 0.5) for s in starts])
        state = np.where(sea >= 0.8, "sea", np.where(port >= 0.8, "port", "transition"))
        for st in ("sea", "port", "transition"):
            pool = starts[state == st]
            rng.shuffle(pool)
            for tname, ti in targets.items():
                used = 0
                for s in pool:
                    if used >= N_PER_CELL:
                        break
                    span = slice(s - ctx, s + g + ctx)
                    y = X[ti, span]
                    if np.isfinite(y).mean() < 0.95:
                        continue
                    L_, Gp, Rr = slice(s - ctx, s), slice(s, s + g), slice(s + g, s + g + ctx)
                    yl, yg, yr = X[ti, L_], X[ti, Gp], X[ti, Rr]
                    if not (np.isfinite(yl[-1]) and np.isfinite(yr[0])) or np.isfinite(yg).mean() < 0.95:
                        continue
                    ctx_vals = np.r_[yl, yr]; sd = np.nanstd(ctx_vals)
                    if not sd > 1e-9:
                        continue
                    used += 1
                    truth = yg
                    lin = np.interp(np.arange(g), [-1, g], [yl[-1], yr[0]])
                    cmean = np.full(g, np.nanmean(ctx_vals))
                    lo, hi = np.nanmin(ctx_vals), np.nanmax(ctx_vals); wd = hi - lo
                    yl_f = pd.Series(yl).interpolate(limit_direction="both").to_numpy()
                    yr_f = pd.Series(yr).interpolate(limit_direction="both").to_numpy()
                    preds = {"A": {"linear": lin, "context_mean": cmean,
                                   "chronos2_uni": np.clip(c2(yl_f, yr_f, None, None, None, g), lo - wd, hi + wd)}}
                    # scenario B: single-tag failure, other tags visible over the gap
                    Xc = np.c_[X[:, L_], X[:, Rr]]
                    vis = np.isfinite(Xc[ti])
                    with np.errstate(all="ignore"):
                        r = np.array([abs(np.corrcoef(Xc[ti, vis & np.isfinite(Xc[j])], Xc[j, vis & np.isfinite(Xc[j])])[0, 1])
                                      if (vis & np.isfinite(Xc[j])).sum() > 20 else 0 for j in range(len(X))])
                    r = np.nan_to_num(r); r[ti] = 0
                    okgap = np.isfinite(X[:, Gp]).mean(1) >= 0.95
                    r[(r >= R_TH) | ~okgap] = 0
                    top = np.argsort(-r)[:K]; top = top[r[top] > 0]
                    if len(top):
                        fill = lambda A_: pd.DataFrame(A_.T).interpolate(limit_direction="both").to_numpy().T
                        CL, CG, CR = fill(X[top][:, L_]), fill(X[top][:, Gp]), fill(X[top][:, Rr])
                        cm, cs = np.nanmean(np.c_[CL, CR], 1, keepdims=True), np.nanstd(np.c_[CL, CR], 1, keepdims=True) + 1e-9
                        z = lambda A_: np.clip((A_ - cm) / cs, -10, 10)
                        rid = np.clip(zfit(np.r_[yl, yr], np.c_[CL, CR])(CG), lo - wd, hi + wd)
                        c2c = np.clip(c2(yl_f, yr_f, z(CL), z(CG), z(CR), g), lo - wd, hi + wd)
                        preds["B"] = {"linear": lin, "ridge10": rid, "chronos2_cov": c2c}
                    tot = np.nansum(truth)
                    level = float(np.nanmean(np.abs(ctx_vals)))
                    # RV1-6: speed-power relation fitted on the whole span (context + gap), truth versus imputed gap
                    sp_ref = None
                    if tname == "shaft_power" and st == "sea":
                        V = np.r_[sog[L_], sog[Gp], sog[Rr]]; Pt = np.r_[yl, truth, yr]

                        def sp_fit(Pv):
                            okf = np.isfinite(V) & np.isfinite(Pv) & (V >= 5) & (Pv > 0)
                            if okf.sum() < 30 or np.std(np.log(V[okf])) < 1e-3:
                                return None
                            b_, a_ = np.polyfit(np.log(V[okf]), np.log(Pv[okf]), 1)
                            return float(np.exp(a_ + b_ * np.log(np.median(V[okf]))))
                        sp_ref = sp_fit(Pt)
                    for sc, P in preds.items():
                        for m, p in P.items():
                            okm = np.isfinite(truth)
                            rows.append({"vessel": v, "fleet": fleet_of[v], "length": lab, "steps": g, "state": st,
                                         "target": tname, "scenario": sc, "method": m,
                                         "nmae": float(np.abs(p[okm] - truth[okm]).mean() / sd),
                                         "mae": float(np.abs(p[okm] - truth[okm]).mean()), "level": level, "start": int(s),
                                         "sp_dev_pct": (lambda q: float(abs(q / sp_ref - 1) * 100) if (sp_ref and q) else np.nan)(
                                             sp_fit(np.r_[yl, np.where(okm, p, np.nan), yr])) if sp_ref else np.nan,
                                         "total_err_pct": float(abs(np.nansum(np.where(okm, p, 0)) - tot) / abs(tot) * 100)
                                         if abs(tot) > 1e-9 and tname != "sog" else np.nan})
    print(f"{v}: {len(rows)} rows ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_parquet(out / ("long_gaps_short.parquet" if os.environ.get("R15_SHORT") else "long_gaps.parquet"), index=False)

df = pd.DataFrame(rows)
df.to_parquet(out / ("long_gaps_short.parquet" if os.environ.get("R15_SHORT") else "long_gaps.parquet"), index=False)
print("series per scenario/length/state:")
print(df[df.method == "linear"].groupby(["scenario", "length", "state"]).size().unstack())
