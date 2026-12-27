"""U15 verdict: key tags (A), fuel totals (B), FuelCast (C).

    python explore/u15_verdict.py results_explore
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1]) / "series"
A = pd.read_parquet(R / "u15_key.parquet")
g = A.groupby(["vessel", "gap", "group", "method"]).mae_native.mean().unstack()
ref = g[["linear", "ridge10"]].min(1)
pv = g.div(ref, axis=0).groupby(["vessel", "gap"]).mean()
c = (pv.chronos2_cov <= 0.90).groupby("vessel").all()
print(f"U15-1 key groups chronos2_cov <= 0.90 x min(linear, ridge10): {int(c.sum())}/{len(c)} {'MET' if c.sum() >= 6 else 'NOT MET'}")
print(pv.round(3).to_string())
print("\nper group, ratio vs linear (vessel mean, 16/32 pooled):")
print(g.div(g.linear, axis=0).groupby(["group", "vessel"]).mean().groupby("group").mean().round(3).to_string())
print("series per group:", A[A.method == "linear"].groupby("group").size().to_dict())
B = pd.read_parquet(R / "u15_fuel.parquet")
b = B.groupby(["vessel", "method"]).total_err_pct.mean().unstack()
c = b.chronos2_uni <= 0.90 * b.linear
print(f"\nU15-2 fuel window-total error chronos2_uni <= 0.90 x linear: {int(c.sum())}/{len(c)} {'MET' if c.sum() >= 6 else 'NOT MET'}")
print(b.round(4).to_string())
print("pooled mean / p95 total error (%):", B.groupby("method").total_err_pct.agg(["mean", lambda x: np.quantile(x, .95)]).round(4).to_dict())
print("series:", (B.method == "linear").sum(), "gap p50:", B[B.method == "linear"].gap.median())
C = pd.read_parquet(R / "u15_fuelcast.parquet")
h = C[C.scenario == "hard"].groupby(["vessel", "gap", "method"]).err.mean().unstack()
c = (h.chronos2_cov <= 0.95 * h[["linear", "ridge5"]].min(1)).groupby("vessel").all()
print(f"\nU15-3 FuelCast hard chronos2_cov <= 0.95 x min(linear, ridge5): {int(c.sum())}/{len(c)} {'MET' if c.sum() >= 2 else 'NOT MET'}")
t = C.groupby(["scenario", "vessel", "gap", "method"]).err.mean().unstack()
print(t.div(t.linear, axis=0).round(3).to_string())
