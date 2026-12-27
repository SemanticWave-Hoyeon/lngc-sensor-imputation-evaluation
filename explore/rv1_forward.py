"""RV1-5b: strictly causal forward-only filling (protocol addendum RV1-5b).

Same series as rv1_robustness. For a gap that starts at s0, only minutes before s0 of the target are used, and
the choice of covariates, the companion rule, the standardisation and the range guard are computed from those
minutes; covariates are read up to the current minute.

    python -m explore.rv1_forward --data data/u10_windows --out results_explore/rv1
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
from .rv1_robustness import ridge

warnings.filterwarnings("ignore")
L, K = 512, 10


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    R_TH = float(protocol()["U8"]["companion_r"])
    pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map=a.device)
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text()); out = Path(a.out)
    ref = pd.read_parquet(out / "robustness.parquet").query("method == 'linear'")
    rows = []; t0 = time.time()
    for v, info in man["vessels"].items():
        W32 = np.load(d / f"{v}.npy"); W = W32.astype(np.float64); O = np.isfinite(W)
        for (scen, g), part in ref[ref.vessel == v].groupby(["scenario", "gap"]):
            s0 = (L // 2 - g // 2) // 8 * 8; gap = np.zeros(L, bool); gap[s0:s0 + g] = True
            past = np.zeros(L, bool); past[:s0] = True
            meta, its_u, its_c, nat = [], [], [], {"hold": [], "ridge10_past": []}
            for w, c in zip(part.window, part.channel):
                X = W[w]; x = X[c]; pm = O[w, c] & past
                x32 = W32[w, c]; sfull = float(np.nanstd(x32[O[w, c]]))
                mz, sv = float(np.median(x[pm])), float(np.std(x[pm]))
                sv = sv if sv > 1e-9 else 1.0
                r = corr_rows(X, c, pm); hid = np.zeros(len(X), bool); hid[c] = True
                if scen == "hard":
                    hid |= r >= R_TH
                cand = ~hid & O[w][:, gap].all(1)
                top = cov_set(X, c, pm, cand, K)
                lo, hi = x[pm].min(), x[pm].max()
                meta.append((w, c, x[gap], sfull, lo, hi, hi - lo, mz, sv))
                z = np.where(pm, (x - mz) / sv, np.nan).astype(np.float32)
                cm, cs = zstat(X[top], np.isfinite(X[top]) & past[None, :])
                Cz = np.clip((X[top] - cm) / cs, -10, 10).astype(np.float32)
                its_u.append(c2_inputs(z, np.zeros((0, L), np.float32), s0, g, 0, False))
                its_c.append(c2_inputs(z, Cz, s0, g, K, False))
                last = x[:s0][np.isfinite(x[:s0])][-1]
                nat["hold"].append(np.full(g, last))
                nat["ridge10_past"].append(ridge(X[top][:, pm].T, x[pm], X[top][:, gap].T) if len(top) else None)
            for name, its in (("c2_fwd_uni", its_u), ("c2_fwd_cov", its_c)):
                nat[name] = []
                for b in range(0, len(its), 256):
                    _, m = pipe.predict_quantiles(its[b:b + 256], prediction_length=g, quantile_levels=[0.5])
                    for i in range(len(m)):
                        sv, mz = meta[b + i][8], meta[b + i][7]
                        nat[name].append(m[i].float().cpu().numpy().reshape(-1)[:g] * sv + mz)
            for meth, ps in nat.items():
                for (w, c, truth, sfull, lo, hi, wd, mz, sv), p in zip(meta, ps):
                    if p is None:
                        p = np.full(g, np.nan)
                    elif meth != "hold":
                        p = np.clip(p, lo - wd, hi + wd)
                    rows.append((v, info["fleet"], scen, g, int(w), int(c), meth, float(np.abs(p - truth).mean() / sfull)))
            print(f"[rv1-5b] {v} {scen} gap {g}: {len(meta)} series ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows, columns=["vessel", "fleet", "scenario", "gap", "window", "channel", "method", "err"])
    hold = df[df.method == "hold"].set_index(["vessel", "scenario", "gap", "window", "channel"]).err
    k = pd.MultiIndex.from_frame(df[["vessel", "scenario", "gap", "window", "channel"]])
    df["err"] = df.err.fillna(pd.Series(hold.reindex(k).to_numpy(), index=df.index))     # no usable tag: hold
    df.to_parquet(out / "forward.parquet", index=False)
    print(df.groupby(["scenario", "method"]).err.mean().unstack().round(3), flush=True)


if __name__ == "__main__":
    main()
