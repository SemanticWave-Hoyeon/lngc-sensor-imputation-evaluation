"""R15b (2): operating-state labels for the existing short-gap results (U12, U13b), R15 thresholds on SOG over the
gap minutes of each U10 window. Descriptive reanalysis, no model runs.

    python explore/r15_short_states.py results_explore data/u10_windows
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, D = Path(sys.argv[1]), Path(sys.argv[2]); L = 512
man = json.loads((D / "manifest.json").read_text())


def state_of(v, keys, centred_by8):
    W = np.load(D / f"{v}.npy", mmap_mode="r")
    si = next(i for i, n in enumerate(man["vessels"][v]["channels"]) if re.search(r"/GPS1/Sog$", n))
    out = []
    for w, g in keys:
        s0 = (L // 2 - g // 2) // 8 * 8 if centred_by8 else L // 2 - g // 2
        sog = np.asarray(W[w, si, s0:s0 + g], float)
        sea, port = np.nanmean(sog >= 5), np.nanmean(sog < 0.5)
        out.append("sea" if sea >= 0.8 else "port" if port >= 0.8 else "transition")
    return out


def geo(df, a, b):
    m = df.groupby(["vessel", "method"]).err.mean().unstack()
    r = (m[a] / m[b]).dropna()
    return round(float(np.exp(np.log(r).mean())), 3), int((r < 1).sum()), len(r)


res = []
u12 = pd.read_parquet(R / "series" / "u12.parquet")
k = u12[["vessel", "window", "gap"]].drop_duplicates()
k["state"] = None
for v, kv in k.groupby("vessel"):
    k.loc[kv.index, "state"] = state_of(v, zip(kv.window, kv.gap), True)
u12 = u12.merge(k, on=["vessel", "window", "gap"])
for sc in ("single", "hard"):
    for st in ("sea", "transition", "port"):
        x = u12[(u12.scenario == sc) & (u12.state == st)]
        n = x[x.method == "linear"].shape[0]
        res.append({"source": "U12 16/32 min", "scenario": sc, "state": st, "n": n,
                    "c2cov_lin": geo(x, "chronos2_cov", "linear"), "ridge_lin": geo(x, "ridge5", "linear"),
                    "c2cov_ridge": geo(x, "chronos2_cov", "ridge5")})
o = pd.read_parquet(R / "series" / "u13b.parquet")
k = o[["vessel", "window", "gap"]].drop_duplicates()
k["state"] = None
for v, kv in k.groupby("vessel"):
    k.loc[kv.index, "state"] = state_of(v, zip(kv.window, kv.gap), False)
o = o.merge(k, on=["vessel", "window", "gap"])
for st in ("sea", "transition", "port"):
    x = o[o.state == st]
    res.append({"source": "U13b outages 2-160 min", "scenario": "outage", "state": st, "n": x[x.method == "linear"].shape[0],
                "c2uni_lin": geo(x, "chronos2_uni", "linear"), "kalman_lin": geo(x, "kalman_ll", "linear")})
T = pd.DataFrame(res)
(R / "r15").mkdir(exist_ok=True); T.to_csv(R / "r15" / "short_gap_states.csv", index=False)
print(T.to_string(index=False))
