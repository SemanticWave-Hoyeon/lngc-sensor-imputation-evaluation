"""RV1-8: fleet-level sensitivity of the main comparisons (protocol addendum RV1-8).

Reanalysis of existing per-series errors; no model runs. For each comparison: pooled ratio with the two-stage
bootstrap, per-fleet ratios, leave-one-fleet-out ratios, and t intervals on the log scale with the vessel
(df = vessels - 1) or the fleet (df = fleets - 1) as the unit.

    python explore/rv1_fleet_sensitivity.py results_explore
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R = Path(sys.argv[1]); S = R / "series"
rng = np.random.default_rng(8)
man = json.loads((R / "manifests" / "u10_manifest.json").read_text())["vessels"]
FLEET = {v: {"beta": "Beta", "gamma": "Gamma"}[i["fleet"]] for v, i in man.items()}


def per_vessel(df, a, b):
    out = {}
    for v, part in df.groupby("vessel"):
        P = part.pivot_table(index=["window", "channel", "gap"], columns="method", values="err")
        if a not in P or b not in P:
            continue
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
    return float(np.exp(np.log(pt).mean())), *np.percentile(bs, [2.5, 97.5]), pt, vs


def t_int(logs):
    n = len(logs); m = np.mean(logs)
    if n < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * np.std(logs, ddof=1) / np.sqrt(n)
    return float(np.exp(m - h)), float(np.exp(m + h))


fresh = pd.read_parquet(S / "u12.parquet")
u10 = pd.read_parquet(S / "u10_mean.parquet")
alpha = pd.concat([pd.read_parquet(S / "u13a.parquet"), pd.read_parquet(S / "u9.parquet").query("method == 'saits_fleet'")], ignore_index=True)
bg = pd.concat([fresh, u10.query("method == 'saits_fleet'")], ignore_index=True)
allv = pd.concat([bg, alpha], ignore_index=True)
outg = pd.read_parquet(S / "u13b.parquet").assign(scenario="outage")
u14 = pd.read_parquet(S / "u14.parquet")
COMP = [("C2+cov / ridge5, one tag", allv.query("scenario == 'single'"), "chronos2_cov", "ridge5"),
        ("C2+cov / ridge5, companions", allv.query("scenario == 'hard'"), "chronos2_cov", "ridge5"),
        ("ridge5 / fleet SAITS, one tag", allv.query("scenario == 'single'"), "ridge5", "saits_fleet"),
        ("ridge5 / fleet SAITS, companions", allv.query("scenario == 'hard'"), "ridge5", "saits_fleet"),
        ("C2 uni / linear, outages", outg, "chronos2_uni", "linear"),
        ("scratch / pretrained, companions", u14.query("scenario == 'hard'"), "chronos2_scratch_cov", "chronos2_cov"),
        ("scratch / pretrained, one tag", u14.query("scenario == 'single'"), "chronos2_scratch_cov", "chronos2_cov")]
rows = []
for name, df, a, b in COMP:
    per = per_vessel(df, a, b)
    fl = {v: FLEET.get(v, "Alpha") for v in per}
    g, lo, hi, pt, vs = boot(per)
    tl, th = t_int(np.log(pt))
    rows.append({"comparison": name, "unit": "all vessels", "n": len(vs), "ratio": g, "lo": lo, "hi": hi, "t_lo": tl, "t_hi": th,
                 "same_side": int(((pt < 1) == (g < 1)).sum())})
    fr = {}
    for f in sorted(set(fl.values())):
        sub = {v: per[v] for v in per if fl[v] == f}
        gf, lf, hf, ptf, _ = boot(sub)
        fr[f] = gf
        rows.append({"comparison": name, "unit": f"fleet {f}", "n": len(sub), "ratio": gf, "lo": lf, "hi": hf,
                     "same_side": int(((ptf < 1) == (g < 1)).sum())})
    if len(fr) > 2:
        for f in fr:
            sub = {v: per[v] for v in per if fl[v] != f}
            gf, lf, hf, _, _ = boot(sub)
            rows.append({"comparison": name, "unit": f"without {f}", "n": len(sub), "ratio": gf, "lo": lf, "hi": hf})
    lf_ = np.log(list(fr.values())); tl, th = t_int(lf_)
    rows.append({"comparison": name, "unit": "fleets as units", "n": len(fr), "ratio": float(np.exp(lf_.mean())), "t_lo": tl, "t_hi": th,
                 "same_side": int(((np.exp(lf_) < 1) == (g < 1)).sum())})
T = pd.DataFrame(rows)
(R / "rv1").mkdir(exist_ok=True); T.to_csv(R / "rv1" / "fleet_sensitivity.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(3).to_string(index=False))
