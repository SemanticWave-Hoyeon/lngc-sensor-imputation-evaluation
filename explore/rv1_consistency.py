"""RV1-7: physical consistency of independently imputed shaft power, torque and speed
(protocol addendum RV1-7).

    python -m explore.rv1_consistency --data data/u10_windows --out results_explore/rv1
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
from .impute_u12 import cov_set, zstat
from .rv1_robustness import c2_run, ridge

warnings.filterwarnings("ignore")
L, K = 512, 10


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--max_windows", type=int, default=10 ** 6)
    a = ap.parse_args()
    R_TH = float(protocol()["U8"]["companion_r"])
    pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map=a.device)
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text())
    rows = []; t0 = time.time()
    for v, info in man["vessels"].items():
        names = info["channels"]
        shafts = []
        for e in (1, 2):
            tri = [f"/Engine/MainEngine{e}/Shaft/{q}" for q in ("Power", "Torque", "Speed")]
            if all(t in names for t in tri):
                shafts.append((e, [names.index(t) for t in tri]))
        if not shafts:
            continue
        W = np.load(d / f"{v}.npy").astype(np.float64); O = np.isfinite(W)
        for g in (16, 32):
            s0 = (L // 2 - g // 2) // 8 * 8; gap = np.zeros(L, bool); gap[s0:s0 + g] = True
            meta, its, nat = [], [], []
            for w in range(min(len(W), a.max_windows)):
                X = W[w]
                for e, ix in shafts:
                    if not O[w][ix].all() or np.median(X[ix[2]]) <= 20 or np.min(X[ix[0]]) <= 0 or np.min(X[ix[1]]) <= 0:
                        continue
                    vis = ~gap
                    kappa = float(np.median(X[ix[0], vis] / (X[ix[1], vis] * X[ix[2], vis])))
                    hid = np.zeros(len(X), bool); hid[ix] = True
                    for c in ix:
                        hid |= corr_rows(X, c, O[w, c] & vis) >= R_TH
                    cand = ~hid & O[w][:, gap].all(1)
                    rec = {"w": w, "e": e, "kappa": kappa, "truth": X[ix][:, gap], "pbar": float(X[ix[0], vis].mean()), "pred": {}}
                    for j, c in enumerate(ix):
                        x = X[c]; mz, sv = np.median(x[vis]), np.std(x[vis])
                        sv = sv if sv > 1e-9 else 1.0
                        top = cov_set(X, c, vis, cand, K)
                        lo, hi = x[vis].min(), x[vis].max(); wd = hi - lo
                        lin = np.interp(np.arange(s0, s0 + g), [s0 - 1, s0 + g], [x[s0 - 1], x[s0 + g]])
                        rg = ridge(X[top][:, vis].T, x[vis], X[top][:, gap].T) if len(top) else None
                        rec["pred"].setdefault("linear", [None] * 3)[j] = lin
                        rec["pred"].setdefault("ridge10", [None] * 3)[j] = lin if rg is None else np.clip(rg, lo - wd, hi + wd)
                        cm, cs = zstat(X[top], np.isfinite(X[top]) & vis[None, :])
                        its.append((np.where(vis, (x - mz) / sv, np.nan).astype(np.float32),
                                    np.clip((X[top] - cm) / cs, -10, 10).astype(np.float32), s0))
                        nat.append((len(meta), j, mz, sv, lo, hi, wd))
                    meta.append(rec)
            if not meta:
                continue
            F, Bk = c2_run(pipe, its, g, K)
            lam = 1.0 - (np.arange(g) + 0.5) / g
            for q, (i, j, mz, sv, lo, hi, wd) in enumerate(nat):
                meta[i]["pred"].setdefault("chronos2_cov", [None] * 3)[j] = np.clip((lam * F[q] + (1 - lam) * Bk[q]) * sv + mz, lo - wd, hi + wd)
            for rec in meta:
                Pt, Qt, Nt = rec["truth"]; kp, pb = rec["kappa"], rec["pbar"]
                base = float(np.abs(Pt - kp * Qt * Nt).mean() / pb)
                for m, (Ph, Qh, Nh) in rec["pred"].items():
                    der = kp * Qh * Nh
                    # projection: scale the three imputations by a common-log correction so that P = kappa Q n
                    lr = np.log(np.maximum(Ph, 1e-9)) - np.log(np.maximum(der, 1e-9))
                    Pp = Ph * np.exp(-lr / 3)
                    rows.append({"vessel": v, "fleet": info["fleet"], "gap": g, "window": rec["w"], "shaft": rec["e"], "method": m,
                                 "incons": float(np.abs(Ph - der).mean() / pb), "incons_truth": base,
                                 "err_P": float(np.abs(Ph - Pt).mean() / pb), "err_P_derived": float(np.abs(der - Pt).mean() / pb),
                                 "err_P_projected": float(np.abs(Pp - Pt).mean() / pb),
                                 "err_Q": float(np.abs(Qh - Qt).mean() / np.mean(Qt)), "err_N": float(np.abs(Nh - Nt).mean() / np.mean(Nt)),
                                 "move": float(np.std(Pt) / pb), "incons_max": float(np.abs(Ph - der).max() / pb),
                                 "incons_truth_max": float(np.abs(Pt - kp * Qt * Nt).max() / pb)})
            print(f"[rv1-7] {v} gap {g}: {len(meta)} triples ({time.time() - t0:.0f}s)", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_parquet(out / "consistency.parquet", index=False)
    pd.set_option("display.width", 200)
    print((df.groupby("method")[["incons", "incons_truth", "err_P", "err_P_derived", "err_P_projected", "err_Q", "err_N"]].median() * 100).round(3))


if __name__ == "__main__":
    main()
