"""RV1 verdicts for the revision experiments (protocol addendum RV1): robustness of the comparison to the
baseline family, to forward-only use and to degraded covariates, and physical consistency.

    python -m explore.rv1_verdict results_explore
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1])
rng = np.random.default_rng(2701)
lines = []


def say(s=""):
    print(s); lines.append(s)


def per_vessel(df, a, b):
    out = {}
    for v, part in df.groupby("vessel"):
        P = part.pivot_table(index=["window", "channel", "gap"], columns="method", values="err")
        g = P[[a, b]].dropna().groupby(level="window").sum()
        out[v] = (g[a].to_numpy(), g[b].to_numpy())
    return out


def boot(per, n=2000):
    vs = sorted(per)
    pt = np.array([per[v][0].sum() / per[v][1].sum() for v in vs])
    bs = []
    for _ in range(n):
        logs = []
        for v in rng.choice(vs, len(vs)):
            sa, sb = per[v]; i = rng.integers(0, len(sa), len(sa))
            logs.append(np.log(sa[i].sum() / sb[i].sum()))
        bs.append(np.exp(np.mean(logs)))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(np.exp(np.log(pt).mean())), lo, hi, int((pt < 1).sum()), len(pt), pt.min(), pt.max()


def ratio(df, a, b):
    r, lo, hi, nb, n, mn, mx = boot(per_vessel(df, a, b))
    say(f"    {a:22s} / {b:16s} {r:.3f} [{lo:.3f}, {hi:.3f}]  better on {nb}/{n}  vessel range {mn:.3f}-{mx:.3f}")
    return r, nb


d = pd.read_parquet(R / "rv1" / "robustness.parquet")
say(f"ROBUSTNESS  {(d.method == 'linear').sum()} series, {d.vessel.nunique()} vessels, gaps 16 and 32 pooled")
for sc, name in (("single", "one tag missing"), ("hard", "tag and companions missing")):
    s = d[d.scenario == sc]
    say(f"\n== {name}")
    say("  mean normalised error by method: " + ", ".join(f"{k} {v:.3f}" for k, v in s.groupby("method").err.mean().sort_values().items()))
    say("  RV1-2 nonlinear within-window baselines on the same ten tags")
    for a, b in (("chronos2_cov", "ridge10"), ("chronos2_cov", "krr10"), ("chronos2_cov", "gbm10"), ("krr10", "ridge10"),
                 ("gbm10", "ridge10"), ("ridge10", "ridge5"), ("chronos2_cov", "linear"), ("gbm10", "linear")):
        ratio(s, a, b)
    m = s.groupby(["vessel", "method"]).err.mean().unstack()
    best = m[["ridge10", "krr10", "gbm10"]].min(axis=1)
    say(f"    expectation RV1-2: chronos2_cov below the best of ridge10, krr10, gbm10 on {(m.chronos2_cov < best).sum()}/8 vessels "
        f"(geometric-mean ratio {np.exp(np.log(m.chronos2_cov / best).mean()):.3f})")
    say("  RV1-5 forward-only use (no value after the gap start for the target)")
    for a, b in (("c2_fwd_cov", "hold"), ("c2_fwd_cov", "ridge10_past"), ("c2_fwd_cov", "chronos2_cov"), ("c2_fwd_cov", "linear"),
                 ("c2_fwd_uni", "hold"), ("c2_fwd_uni", "chronos2_uni"), ("ridge10_past", "hold"), ("ridge10_past", "ridge10"), ("hold", "linear")):
        ratio(s, a, b)
    best = m[["hold", "ridge10_past"]].min(axis=1)
    say(f"    expectation RV1-5: c2_fwd_cov <= 0.9 x best of hold, ridge10_past on {(m.c2_fwd_cov <= 0.9 * best).sum()}/8 vessels")
    say("  RV1-4 covariates partly missing over the gap, and covariate gaps shifted against the target gap")
    for f in (25, 50, 75):
        ratio(s, f"chronos2_cov_drop{f}", "chronos2_cov"); ratio(s, f"ridge10_drop{f}", "ridge10")
        ratio(s, f"chronos2_cov_drop{f}", f"ridge10_drop{f}")
    ratio(s, "chronos2_cov_drop75", "chronos2_uni"); ratio(s, "chronos2_cov_drop75", "linear"); ratio(s, "ridge10_drop75", "linear")
    ratio(s, "chronos2_cov_async", "chronos2_cov"); ratio(s, "ridge10_async", "ridge10"); ratio(s, "chronos2_cov_async", "ridge10_async")
    say(f"    expectation RV1-4: chronos2_cov_drop50 below ridge10_drop50 on {(m.chronos2_cov_drop50 < m.ridge10_drop50).sum()}/8 vessels")

f = pd.read_parquet(R / "rv1" / "forward.parquet")
f = pd.concat([f, d[d.method.isin(["chronos2_cov", "chronos2_uni", "linear", "ridge10"])]], ignore_index=True)
say(f"\nFORWARD-ONLY, STRICTLY CAUSAL (RV1-5b)  {(f.method == 'hold').sum()} series")
for sc, name in (("single", "one tag missing"), ("hard", "tag and companions missing")):
    s = f[f.scenario == sc]
    say(f"== {name}")
    for a_, b_ in (("c2_fwd_cov", "hold"), ("c2_fwd_cov", "ridge10_past"), ("c2_fwd_cov", "chronos2_cov"), ("c2_fwd_cov", "linear"),
                   ("c2_fwd_uni", "hold"), ("c2_fwd_uni", "chronos2_uni"), ("ridge10_past", "hold"), ("ridge10_past", "ridge10")):
        ratio(s, a_, b_)
    m = s.groupby(["vessel", "method"]).err.mean().unstack()
    best = m[["hold", "ridge10_past"]].min(axis=1)
    say(f"    expectation RV1-5b: c2_fwd_cov <= 0.9 x best of hold, ridge10_past on {(m.c2_fwd_cov <= 0.9 * best).sum()}/8 vessels")

c = pd.read_parquet(R / "rv1" / "consistency.parquet")
n = len(c) // c.method.nunique()
say(f"\nCONSISTENCY (RV1-7)  {n} shaft windows, {c.vessel.nunique()} vessels, power, torque and speed hidden with companions, gaps 16 and 32")
c["stratum"] = pd.cut(c.move, [-1, 0.01, 0.03, 10], labels=["<1%", "1-3%", ">=3%"])
cols = ["incons", "incons_truth", "err_P", "err_P_derived", "err_P_projected", "err_Q", "err_N"]
pd.set_option("display.width", 250)
say("  medians, % of mean visible power (torque and speed errors in % of their means)")
say((c.groupby("method")[cols].median() * 100).round(3).to_string())
say("  by movement of power over the gap (std / mean visible power); share of windows: "
    + ", ".join(f"{k} {v / n:.3f}" for k, v in c[c.method == "linear"].stratum.value_counts().sort_index().items()))
say((c.groupby(["stratum", "method"], observed=True)[cols].median() * 100).round(3).to_string())
say("  95th percentile")
say((c.groupby("method")[cols].quantile(0.95) * 100).round(3).to_string())
pv = (c.groupby(["vessel", "method"]).incons.median().unstack() * 100).join((c.groupby("vessel").incons_truth.median() * 100).rename("measured"))
say("  median inconsistency per vessel, %"); say(pv.round(3).to_string())
say(f"  share of windows in which the imputed triple is less consistent than the measured one: "
    + ", ".join(f"{k} {v:.3f}" for k, v in (c.incons > c.incons_truth).groupby(c.method).mean().items()))
med = c.groupby(["vessel", "method"])[["incons", "incons_truth"]].median()
say("  expectation RV1-7 (imputed inconsistency above the measured one on every vessel): "
    + ", ".join(f"{m_} {(g.incons > g.incons_truth).sum()}/{len(g)}" for m_, g in med.groupby(level="method")))
say(f"  expectation RV1-7 (median inconsistency of chronos2_cov below 2%): {c[c.method == 'chronos2_cov'].incons.median() * 100:.3f}%")
(R / "verdicts").mkdir(exist_ok=True)
(R / "verdicts" / "rv1.txt").write_text("\n".join(lines) + "\n")
