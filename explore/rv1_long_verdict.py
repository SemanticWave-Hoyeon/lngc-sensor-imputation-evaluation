"""RV1-9 / RV1-6 verdict: absolute errors of long gaps, their uncertainty and the effect on a speed-power fit.

    python -m explore.rv1_long_verdict results_explore
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1])
rng = np.random.default_rng(2709)
ORDER = ["3h", "6h", "12h", "24h", "48h", "72h", "1week"]
lines = []


def say(s=""):
    print(s); lines.append(s)


def boot_median(g, col, n=2000):
    """Median over gaps with a two-stage bootstrap interval (vessels, then gaps within vessels)."""
    per = {v: x[col].dropna().to_numpy() for v, x in g.groupby("vessel")}
    per = {v: a for v, a in per.items() if len(a)}
    vs = sorted(per)
    if not vs:
        return np.nan, np.nan, np.nan
    bs = []
    for _ in range(n):
        bs.append(np.median(np.concatenate([rng.choice(per[v], len(per[v])) for v in rng.choice(vs, len(vs))])))
    return float(np.median(np.concatenate([per[v] for v in vs]))), *np.percentile(bs, [2.5, 97.5])


fs = [R / "rv1" / "long_gaps_short.parquet", R / "rv1" / "long_gaps.parquet"]
d = pd.concat([pd.read_parquet(f) for f in fs if f.exists()], ignore_index=True)
d["rel"] = 100 * d.mae / d.level
d["length"] = pd.Categorical(d.length, [k for k in ORDER if k in set(d.length)], ordered=True)
rows = []
for scen, sname in (("B", "single tag missing, related tags recorded"), ("A", "whole logger missing")):
    for state in ("sea", "transition"):
        for tg in ("shaft_power", "me_fuel_gas", "generator_power", "sog"):
            x = d[(d.scenario == scen) & (d.state == state) & (d.target == tg)]
            if x.empty:
                continue
            say(f"\n== {sname}; {state}; {tg}")
            for (ln, m), g in x.groupby(["length", "method"], observed=True):
                med, lo, hi = boot_median(g, "rel")
                r = {"scenario": scen, "state": state, "target": tg, "length": ln, "method": m, "n": len(g), "vessels": g.vessel.nunique(),
                     "mae_median": g.mae.median(), "level_median": g.level.median(), "rel_median": med, "rel_lo": lo, "rel_hi": hi,
                     "rel_p90": g.rel.quantile(0.9), "share_within_2pct": float((g.rel <= 2).mean()),
                     "total_err_median": g.total_err_pct.median(), "total_err_p90": g.total_err_pct.quantile(0.9)}
                if tg == "shaft_power":
                    sp, slo, shi = boot_median(g, "sp_dev_pct")
                    r |= {"sp_median": sp, "sp_lo": slo, "sp_hi": shi, "sp_p90": g.sp_dev_pct.quantile(0.9), "sp_n": int(g.sp_dev_pct.notna().sum())}
                rows.append(r)
                say(f"  {ln:6s} {m:13s} n {len(g):3d} v {g.vessel.nunique()}  MAE {g.mae.median():8.2f}  rel {med:5.2f}% [{lo:5.2f}, {hi:5.2f}] p90 {r['rel_p90']:6.2f}  "
                    f"<=2%: {r['share_within_2pct']:.2f}  total {r['total_err_median']:5.2f}% (p90 {r['total_err_p90']:6.2f})"
                    + (f"  speed-power {r['sp_median']:.2f}% [{r['sp_lo']:.2f}, {r['sp_hi']:.2f}] p90 {r['sp_p90']:.2f} n {r['sp_n']}" if tg == "shaft_power" else ""))
T = pd.DataFrame(rows); T.to_csv(R / "rv1" / "long_abs.csv", index=False)
say("\nEXPECTATIONS (single tag, at sea, Chronos-2 + covariates)")
e = T[(T.scenario == "B") & (T.state == "sea") & (T.method == "chronos2_cov")]
for tg in ("shaft_power", "me_fuel_gas"):
    x = e[e.target == tg]
    say(f"  RV1-9 {tg}: median below 2% at {', '.join(x[x.rel_median < 2].length.astype(str))}; upper bound below 3% at "
        f"{', '.join(x[x.rel_hi < 3].length.astype(str))}; not at {', '.join(x[~(x.rel_hi < 3)].length.astype(str)) or 'none'}")
x = e[(e.target == "shaft_power")]
say("  RV1-6 speed-power deviation median below 1%: " + ", ".join(f"{l} {v:.2f}" for l, v in zip(x.length, x.sp_median)))
if (R / "rv1" / "long_gaps.parquet").exists() and (R / "r15" / "long_gaps.parquet").exists():
    for nm in ("long_gaps", "long_gaps_short"):
        if (R / "rv1" / f"{nm}.parquet").exists():
            a, b = pd.read_parquet(R / "rv1" / f"{nm}.parquet"), pd.read_parquet(R / "r15" / f"{nm}.parquet")
            df = (a.nmae - b.nmae).abs()
            say(f"  reproduction of the stored {nm}: {len(a)} rows, max |diff| {df.max():.4f}, rows above 1e-3: {(df > 1e-3).sum()}; "
                + ", ".join(f"{m} {v:.1e}" for m, v in df.groupby(a.method).max().items()))
(R / "verdicts" / "rv1_long.txt").write_text("\n".join(lines) + "\n")
