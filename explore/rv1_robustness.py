"""RV1-ROB: nonlinear baselines on the same covariates, online (forward-only)
configuration, and partially or asynchronously missing covariates (protocol addendum RV1).

    python -m explore.rv1_robustness --data data/u10_windows --out results_explore/rv1
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline

from .common import CHRONOS2, protocol
from .impute_u8 import corr_rows
from .impute_u12 import c2_inputs, cov_set, zstat

warnings.filterwarnings("ignore")
L, K = 512, 10


def c2_run(pipe, items, g, k):
    """items: (z, C, s0) -> forward and backward median forecasts, each (n, g), backward already re-reversed."""
    F = np.zeros((len(items), g), np.float32); Bk = np.zeros_like(F)
    for b in range(0, len(items), 256):
        ch = items[b:b + 256]
        _, mf = pipe.predict_quantiles([c2_inputs(z, C, s0, g, k, False) for z, C, s0 in ch], prediction_length=g, quantile_levels=[0.5])
        _, mb = pipe.predict_quantiles([c2_inputs(z, C, s0, g, k, True) for z, C, s0 in ch], prediction_length=g, quantile_levels=[0.5])
        for i in range(len(ch)):
            F[b + i] = mf[i].float().cpu().numpy().reshape(-1)[:g]
            Bk[b + i] = mb[i].float().cpu().numpy().reshape(-1)[:g][::-1]
    return F, Bk


def ridge(A, y, G, lam=1e-3):
    ok = np.isfinite(A).all(1) & np.isfinite(y)
    if ok.sum() < 32 or A.shape[1] == 0 or not np.isfinite(G).all():
        return None
    A, y = A[ok], y[ok]
    mu, sd = A.mean(0), A.std(0) + 1e-12
    Z = (A - mu) / sd
    beta = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(A.shape[1]), Z.T @ (y - y.mean()))
    return y.mean() + ((G - mu) / sd) @ beta


def interp_rows(C):
    return pd.DataFrame(C.T).interpolate(limit_direction="both").to_numpy().T


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--max_windows", type=int, default=10 ** 6)
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.kernel_ridge import KernelRidge
    P = protocol(); B = P["U10"]; C = P["RV1"]; R_TH = float(P["U8"]["companion_r"])
    rng = np.random.default_rng(int(C["seed"]))
    pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map=a.device)
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []; t0 = time.time()
    for v, info in man["vessels"].items():
        W32 = np.load(d / f"{v}.npy"); W = W32.astype(np.float64); O = np.isfinite(W)
        drng = np.random.default_rng(int(B["draw_seed"]))
        with np.errstate(all="ignore"):                          # single precision, as in the U10 draws
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W32, 2) > 1e-9)
        for g in (16, 32):                                       # U10 draw procedure, identical draws
            s0 = (L // 2 - g // 2) // 8 * 8; gap = np.zeros(L, bool); gap[s0:s0 + g] = True
            pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
            pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
            usable = rule & O[:, :, gap | pl | pr].all(2)
            wi = np.where(usable.any(1))[0]
            cj = np.array([drng.choice(np.where(usable[i])[0]) for i in wi], dtype=int)
            wi, cj = wi[:a.max_windows], cj[:a.max_windows]
            for scen in ("single", "hard"):
                meta, P_, its = [], {}, {}
                for w, c in zip(wi, cj):
                    X = W[w]; x = X[c]; vm = O[w, c] & ~gap
                    with np.errstate(all="ignore"):
                        x32 = W32[w, c]
                        mz, sv = float(np.nanmedian(x32[vm])), float(np.nanstd(x32[vm])); sfull = float(np.nanstd(x32[O[w, c]]))
                    if not (np.isfinite(sv) and sv > 1e-9 and sfull > 1e-9):
                        continue
                    r = corr_rows(X, c, vm); hid = np.zeros(len(X), bool); hid[c] = True
                    if scen == "hard":
                        hid |= r >= R_TH
                    cand = ~hid & O[w][:, gap].all(1)
                    top = cov_set(X, c, vm, cand, K)
                    truth = x[gap]; lo, hi = np.nanmin(x[vm]), np.nanmax(x[vm]); wd = hi - lo
                    i = len(meta); meta.append((w, c, truth, sfull, lo, hi, wd, mz, sv))
                    z = np.where(vm, (x - mz) / sv, np.nan).astype(np.float32)
                    cm, cs = zstat(X[top], np.isfinite(X[top]) & ~gap[None, :])
                    Cz = np.clip((X[top] - cm) / cs, -10, 10).astype(np.float32)
                    pre = np.zeros(L, bool); pre[:s0] = True
                    A, G = X[top][:, vm].T, X[top][:, gap].T
                    native = {"linear": np.interp(np.arange(s0, s0 + g), [s0 - 1, s0 + g], [x[s0 - 1], x[s0 + g]]),
                              "hold": np.full(g, x[s0 - 1])}
                    for k_ in (5, 10):
                        native[f"ridge{k_}"] = ridge(A[:, :k_], x[vm], G[:, :k_])
                    native["ridge10_past"] = ridge(X[top][:, vm & pre].T, x[vm & pre], G)
                    ok = np.isfinite(A).all(1)
                    if len(top) and ok.sum() >= 32 and np.isfinite(G).all():
                        mu, sd = A[ok].mean(0), A[ok].std(0) + 1e-12
                        Za, Zg, yz = (A[ok] - mu) / sd, (G - mu) / sd, (x[vm][ok] - mz) / sv
                        kr = KernelRidge(kernel="rbf", alpha=float(C["krr"]["alpha"]), gamma=float(C["krr"]["gamma_scale"]) / Za.shape[1]).fit(Za, yz)
                        native["krr10"] = kr.predict(Zg) * sv + mz
                        gb = HistGradientBoostingRegressor(random_state=0, **C["gbm"]).fit(Za, yz)
                        native["gbm10"] = gb.predict(Zg) * sv + mz
                    its.setdefault("uni", []).append((z, np.zeros((0, L), np.float32), s0))
                    its.setdefault("cov", []).append((z, Cz, s0))
                    for fr in C["drop_fractions"]:                # (i) covariates missing over the gap
                        nd = int(round(fr * len(top))); drop = rng.choice(len(top), nd, replace=False) if nd else np.array([], int)
                        Cd = Cz.copy(); Cd[drop][:, gap] = np.nan
                        Cd[np.ix_(drop, np.where(gap)[0])] = np.nan
                        its.setdefault(f"drop{int(fr * 100)}", []).append((z, Cd, s0))
                        keep = np.setdiff1d(np.arange(len(top)), drop)
                        native[f"ridge10_drop{int(fr * 100)}"] = ridge(A[:, keep], x[vm], G[:, keep]) if len(keep) else None
                    Ca = Cz.copy(); Xa = X[top].copy()            # (ii) asynchronous covariate gaps
                    for j in range(len(top)):
                        o = s0 + int(rng.integers(-g, g + 1)); Ca[j, o:o + g] = np.nan; Xa[j, o:o + g] = np.nan
                    its.setdefault("async", []).append((z, Ca, s0))
                    Xi = interp_rows(Xa) if len(top) else Xa
                    native["ridge10_async"] = ridge(Xi[:, vm].T, x[vm], Xi[:, gap].T) if len(top) else None
                    for k_, p in native.items():
                        P_.setdefault(k_, {})[i] = p
                if not meta:
                    continue
                lam = 1.0 - (np.arange(g) + 0.5) / g
                for key, items in its.items():
                    F, Bk = c2_run(pipe, items, g, 0 if key == "uni" else K)
                    name = {"uni": "chronos2_uni", "cov": "chronos2_cov"}.get(key, f"chronos2_cov_{key}")
                    for i, m in enumerate(meta):
                        sv, mz = m[8], m[7]
                        P_.setdefault(name, {})[i] = (lam * F[i] + (1 - lam) * Bk[i]) * sv + mz
                        if key in ("uni", "cov"):
                            P_.setdefault({"uni": "c2_fwd_uni", "cov": "c2_fwd_cov"}[key], {})[i] = F[i] * sv + mz
                for meth, dct in P_.items():
                    for i, p in dct.items():
                        w, c, truth, sfull, lo, hi, wd, mz, sv = meta[i]
                        if p is None:
                            p = P_["linear"][i]
                        elif meth not in ("linear", "hold"):
                            p = np.clip(p, lo - wd, hi + wd)
                        rows.append((v, info["fleet"], scen, g, int(w), int(c), meth, float(np.abs(p - truth).mean() / sfull)))
                print(f"[rv1] {v} {scen} gap {g}: {len(meta)} series ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows, columns=["vessel", "fleet", "scenario", "gap", "window", "channel", "method", "err"]).to_parquet(out / "robustness.parquet", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
