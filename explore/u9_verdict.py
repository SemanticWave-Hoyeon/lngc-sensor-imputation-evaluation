"""U9 verdict: in-window self-validated selection on fresh Alpha windows.

    python explore/u9_verdict.py <series_errors.parquet> [min vessels, default 5] [label prefix, default U9]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

R = pd.read_parquet(sys.argv[1])
NEED = int(sys.argv[2]) if len(sys.argv) > 2 else 5
TAG = sys.argv[3] if len(sys.argv) > 3 else "U9"
M = ["linear", "ridge5", "moment_dapt", "saits_fleet", "svs_noSSL", "svs", "svs_w"]
g = R.groupby(["scenario", "vessel", "gap", "method"]).err.mean().unstack("method")[M]
print(g.round(4).to_string())
for name, scen, a, b, k in ((f"{TAG}-1 hard svs <= 0.95 x ridge5", "hard", "svs", "ridge5", 0.95),
                            (f"{TAG}-2 single svs <= 0.95 x ridge5", "single", "svs", "ridge5", 0.95),
                            (f"{TAG}-3 hard svs <= 0.97 x svs_noSSL", "hard", "svs", "svs_noSSL", 0.97)):
    s = g.loc[scen]; c = (s[a] <= k * s[b]).groupby("vessel").all()
    print(f"{name}: {int(c.sum())}/{len(c)} {'MET' if c.sum() >= NEED else 'NOT MET'} {c.to_dict()}")
p90 = lambda x: np.quantile(x, 0.9)
for col, st in (("err", "mean"), ("err", "median"), ("err", p90), ("err_vis", "mean")):
    t = R.groupby(["scenario", "vessel", "gap", "method"])[col].agg(st).unstack("method")[M]
    print(f"\n-- {col} {st if isinstance(st, str) else 'p90'}: / linear, vessel mean")
    print(t.div(t.linear, axis=0).groupby(["scenario", "gap"]).mean().round(3).to_string())
print("\n-- pick shares (svs)")
print(R[R.method == "svs"].groupby("scenario").pick.value_counts(normalize=True).round(3).unstack().to_string())
S = R.copy(); S["stratum"] = pd.cut(S.best_r_vis, [-0.01, 0.5, 0.9, 0.99, 1.01], labels=["<0.5", "0.5-0.9", "0.9-0.99", ">=0.99"])
for scen in ("single", "hard"):
    t = S[S.scenario == scen].groupby(["stratum", "vessel", "method"], observed=True).err.mean().unstack("method")[M]
    out = t.div(t.linear, axis=0).groupby("stratum", observed=True).mean()
    out["share"] = S[(S.scenario == scen) & (S.method == "linear")].stratum.value_counts(normalize=True)
    print(f"\n-- strata {scen}"); print(out.round(3).to_string())
