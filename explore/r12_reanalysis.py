"""R12 reanalysis of existing results (no new model runs; exploratory, added after review R11).

A. Steady versus transient gaps (U12, Beta+Gamma fresh data): each series is stratified by how much the true
   target moved over the gap, s = std(truth over gap) / std(visible minutes of the window); error ratios to
   linear interpolation per stratum (geometric mean over vessels of ratio of mean errors, as Eq. 2).
B. Key tags in operating terms (U15-A): native MAE as a percentage of the mean level of the target in the
   window, for unambiguous tag types (shaft power, diesel-generator power, main-engine fuel-gas flow, speed
   over ground); medians over series.
C. Expected error reduction under the real gap-length distribution (U13b outages): per gap-length band, the
   ratio of mean errors of univariate Chronos-2 to linear, weighted by the share of missing minutes that the
   band holds in each fleet (real_gaps2 runs, periods without delivered data excluded).

    python explore/r12_reanalysis.py results_explore data/u10_windows
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, D = Path(sys.argv[1]), Path(sys.argv[2])
S = R / "series"
L = 512
man = json.loads((D / "manifest.json").read_text())


def geo(df, a, b="linear", by=None):
    m = df.groupby(([by] if by else []) + ["vessel", "method"]).err.mean().unstack()
    r = np.log(m[a] / m[b])
    return np.exp(r.groupby(level=0).mean()) if by else float(np.exp(r.mean()))


# ------------------------------------------------------------------ A. steady versus transient
u12 = pd.read_parquet(S / "u12.parquet")
keys = u12[u12.method == "linear"][["vessel", "window", "channel", "gap"]].drop_duplicates()
mov = []
for v, kv in keys.groupby("vessel"):
    W = np.load(D / f"{v}.npy", mmap_mode="r")
    for g, kg in kv.groupby("gap"):
        s0 = (L // 2 - g // 2) // 8 * 8
        gap = np.zeros(L, bool); gap[s0:s0 + g] = True
        for w, c in zip(kg.window, kg.channel):
            x = np.asarray(W[w, c], dtype=np.float64)
            vis = np.isfinite(x) & ~gap
            sv = np.nanstd(x[vis]); sg = np.nanstd(x[gap])
            nb = np.r_[x[s0 - g:s0], x[s0 + g:s0 + 2 * g]]           # visible neighbourhood, usable at inference
            sn = np.nanstd(nb - np.nanmean(nb))
            mov.append((v, w, c, g, sg / sv if sv > 1e-9 else np.nan, sn / sv if sv > 1e-9 else np.nan))
mov = pd.DataFrame(mov, columns=["vessel", "window", "channel", "gap", "s", "s_nb"])
A = u12.merge(mov, on=["vessel", "window", "channel", "gap"])
bins = [-1e-9, 0.05, 0.25, 0.5, np.inf]; labs = ["<0.05", "0.05-0.25", "0.25-0.5", ">=0.5"]
A["stratum"] = pd.cut(A.s, bins, labels=labs)
outA = []
for sc in ("single", "hard"):
    a = A[A.scenario == sc]
    share = a[a.method == "linear"].stratum.value_counts(normalize=True).reindex(labs)
    lin_err = a[a.method == "linear"].groupby("stratum", observed=True).err.mean().reindex(labs)
    for st in labs:
        x = a[a.stratum == st]
        outA.append({"scenario": sc, "stratum": st, "share": share[st], "linear_err": lin_err[st],
                     "chronos2_cov": geo(x, "chronos2_cov"), "chronos2_uni": geo(x, "chronos2_uni"),
                     "ridge5": geo(x, "ridge5"), "moment_small": geo(x, "moment_small")})
TA = pd.DataFrame(outA)
# same strata from the visible neighbourhood (inference-time proxy)
A["stratum_nb"] = pd.cut(A.s_nb, bins, labels=labs)
outN = []
for sc in ("single", "hard"):
    a = A[A.scenario == sc]
    share = a[a.method == "linear"].stratum_nb.value_counts(normalize=True).reindex(labs)
    lin_err = a[a.method == "linear"].groupby("stratum_nb", observed=True).err.mean().reindex(labs)
    for st in labs:
        x = a[a.stratum_nb == st]
        outN.append({"scenario": sc, "stratum_nb": st, "share": share[st], "linear_err": lin_err[st],
                     "chronos2_cov": geo(x, "chronos2_cov"), "ridge5": geo(x, "ridge5")})
TN = pd.DataFrame(outN)
print("A2. strata from the visible neighbourhood\n", TN.round(3).to_string(index=False))
TN.to_csv(R / "r12" / "steady_transient_neighbourhood.csv", index=False) if (R / "r12").exists() else None
# hybrid rule: interpolation where the visible neighbourhood is quasi-steady (s_nb below the edge of the quietest
# stratum), Chronos-2 with covariates elsewhere; same series as the strata (constant visible part excluded)
outH = []
for sc in ("single", "hard"):
    a = A[(A.scenario == sc) & A.s_nb.notna()]
    p = a.pivot_table(index=["vessel", "window", "channel", "gap", "s_nb"], columns="method", values="err").reset_index()
    for th in (0.02, 0.05, 0.10):
        hyb = np.where(p.s_nb < th, p.linear, p.chronos2_cov)
        g = p.assign(hyb=hyb).groupby("vessel")[["hyb", "chronos2_cov", "linear"]].mean()
        outH.append({"scenario": sc, "threshold": th, "n_series": len(p), "share_linear": float((p.s_nb < th).mean()),
                     "hybrid_over_c2": float(np.exp(np.log(g.hyb / g.chronos2_cov).mean())),
                     "hybrid_over_linear": float(np.exp(np.log(g.hyb / g.linear).mean()))})
TH = pd.DataFrame(outH)
print("A3. hybrid rule\n", TH.round(3).to_string(index=False))
print("A. steady vs transient (ratio to linear); series stratified:", int(A[(A.method == "linear") & A.s.notna()].shape[0] / 2), "per scenario of", int(A[A.method == "linear"].shape[0] / 2))
print(TA.round(3).to_string(index=False))

# ------------------------------------------------------------------ B. key tags in operating terms
K = pd.read_parquet(S / "u15_key.parquet")
TYPES = {"Shaft power": r"/Shaft/Power$", "Diesel-generator power": r"DieselGenerator\d/Power$|GeneratorEngine\d/Power$",
         "Main-engine fuel-gas flow": r"MainEngine\d?/FuelGas/Flow/MassFlow$", "Speed over ground": r"/GPS1/Sog$"}
K["type"] = None
for t, pat in TYPES.items():
    K.loc[K.tag.str.contains(pat, regex=True), "type"] = t
K = K[K.type.notna()]
lev = {}
for v, kv in K[K.method == "linear"][["vessel", "window", "channel", "gap"]].drop_duplicates().groupby("vessel"):
    W = np.load(D / f"{v}.npy", mmap_mode="r")
    for g, kg in kv.groupby("gap"):
        s0 = (L // 2 - g // 2) // 8 * 8
        gap = np.zeros(L, bool); gap[s0:s0 + g] = True
        for w, c in zip(kg.window, kg.channel):
            x = np.asarray(W[w, c], dtype=np.float64)
            lev[(v, w, c, g)] = np.nanmean(np.abs(x[np.isfinite(x) & ~gap]))
K["level"] = [lev[k] for k in zip(K.vessel, K.window, K.channel, K.gap)]
K = K[K.level > 1e-6]
K["pct"] = 100 * K.mae_native / K.level
outB = []
for t, kt in K.groupby("type"):
    p = kt.pivot_table(index=["vessel", "window", "channel", "gap"], columns="method", values="pct")
    run = (kt[kt.method == "linear"].level.median())
    outB.append({"type": t, "n": len(p), "linear_median_pct": p.linear.median(), "c2cov_median_pct": p.chronos2_cov.median(),
                 "ridge10_median_pct": p.ridge10.median(), "linear_mean_pct": p.linear.mean(), "c2cov_mean_pct": p.chronos2_cov.mean(),
                 "share_c2_better": float((p.chronos2_cov < p.linear).mean())})
TB = pd.DataFrame(outB)
print("\nB. key tags, error in % of operating level\n", TB.round(3).to_string(index=False))

# ------------------------------------------------------------------ C. expected reduction under real gap lengths
O = pd.read_parquet(S / "u13b.parquet")
gb = [2, 4, 9, 17, 65, 161]; gl = ["2-3", "4-8", "9-16", "17-64", "65-160"]
O["band"] = pd.cut(O.gap, gb, right=False, labels=gl)
runs = pd.read_csv(R / "r08" / "real_gaps2_runs.csv"); runs = runs[(runs.len <= 30 * 1440) & (runs.len >= 2) & (runs.len <= 160)]
runs["band"] = pd.cut(runs.len, gb, right=False, labels=gl)
outC = []
for fl in ("beta", "gamma"):
    o = O[O.fleet == fl]
    e = o.groupby(["band", "method"], observed=True).err.mean().unstack()
    w = runs[runs.fleet == fl].groupby("band", observed=True).len.sum(); w = (w / w.sum()).reindex(gl).fillna(0)
    e = e.reindex(gl)
    ok = e.linear.notna() & e.chronos2_uni.notna()
    ww = w[ok] / w[ok].sum()
    outC.append({"fleet": {"beta": "Beta", "gamma": "Gamma"}[fl],
                 "minute_weighted_ratio_c2": float((ww * e.chronos2_uni[ok]).sum() / (ww * e.linear[ok]).sum()),
                 "minute_weighted_ratio_kalman": float((ww * e.kalman_ll[ok]).sum() / (ww * e.linear[ok]).sum()),
                 "bands_used": ",".join(np.array(gl)[ok.values]), **{f"w_{b}": float(w[b]) for b in gl}})
TC = pd.DataFrame(outC)
print("\nC. expected reduction under real gap lengths\n", TC.round(3).to_string(index=False))
out = R / "r12"; out.mkdir(exist_ok=True)
TN.to_csv(out / "steady_transient_neighbourhood.csv", index=False)
TH.to_csv(out / "hybrid_rule.csv", index=False)
TA.to_csv(out / "steady_transient.csv", index=False); TB.to_csv(out / "key_operating_pct.csv", index=False); TC.to_csv(out / "real_gap_weighted.csv", index=False)
