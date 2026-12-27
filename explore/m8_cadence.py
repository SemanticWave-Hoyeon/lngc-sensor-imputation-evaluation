"""M8-2 verdict: same windows built as 1-min means ('mean') and as 1-min snapshots ('snap').
M8-1 (step-like share) comes from `cadence.py <dir> --suffix _snap` on the window arrays.

    python explore/m8_cadence.py <u10 mean series_errors.parquet> <u10 snap series_errors.parquet>
"""
from __future__ import annotations

import sys

import pandas as pd

A, B = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
rows = []
for name, R in (("mean", A), ("snap", B)):
    s = R[(R.scenario == "single") & R.gap.isin([16, 32])]
    g = s.groupby(["vessel", "method"]).err.mean().unstack()
    g["variant"] = name
    rows.append(g)
T = pd.concat(rows).reset_index()
P = T.pivot(index="vessel", columns="variant")
r = (P["ridge5"] / P["linear"])
d = r["snap"] - r["mean"]
print("ridge5 / linear (single, 16/32):"); print(pd.DataFrame({"mean": r["mean"], "snap": r["snap"], "diff": d}).round(3).to_string())
c = (d >= 0.03)
print(f"M8-2 snap less gain by >= 0.03: {int(c.sum())}/{len(c)} {'MET' if c.sum() >= 6 else 'NOT MET'}")
for m in ["svs", "saits_fleet", "moment_dapt"]:
    q = P[m] / P["linear"]
    print(f"{m} / linear: mean {q['mean'].mean():.3f}  snap {q['snap'].mean():.3f}")
