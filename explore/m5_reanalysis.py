"""R06 M5: effective sample size and uncertainty for the key comparisons.

1. Non-overlapping subset: per vessel, windows sorted by end time are kept greedily when their end is
   >= 512 min after the last kept end (no shared minute).
2. Effect = ratio of mean errors (method A / method B) over all series of the comparison, per vessel;
   overall = geometric mean over vessels.
3. 95% CI: two-stage cluster bootstrap (vessels with replacement, then windows - not series - with
   replacement inside each vessel), 2000 resamples. Sign test over vessels (A better than B).

    python explore/m5_reanalysis.py results_explore
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]); RES, MAN = ROOT / "series", ROOT / "manifests"
L = 512
rng = np.random.default_rng(0)


def nonoverlap(ends):
    t = pd.to_datetime(ends).values.astype("datetime64[m]").astype(np.int64)
    keep, last = [], None
    for i in np.argsort(t):
        if last is None or t[i] - last >= L:
            keep.append(i); last = t[i]
    return set(keep)


def sign_p(k, n):
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def compare(df, a, b, manifest, label, stat="mean"):
    man = json.loads(Path(manifest).read_text())["vessels"]
    out = []
    for subset in ("all", "nonoverlap"):
        per_v = {}
        for v, part in df.groupby("vessel"):
            if subset == "nonoverlap":
                part = part[part.window.isin(nonoverlap(man[v]["window_ends"]))]
            P = part.pivot_table(index=["window", "channel", "gap", "scenario"], columns="method", values="err")
            if a not in P or b not in P:
                continue
            P = P[[a, b]].dropna()
            if P.empty:
                continue
            w = P.index.get_level_values("window").to_numpy()
            if stat == "p90":
                per_v[v] = (P, w)
            else:
                g = P.groupby(level="window").agg(["sum", "count"])
                per_v[v] = (g[(a, "sum")].to_numpy(), g[(b, "sum")].to_numpy())
        vs = sorted(per_v)

        def est(pv):
            if stat == "p90":
                P, _ = pv
                return np.quantile(P[a], 0.9) / np.quantile(P[b], 0.9)
            sa, sb = pv
            return sa.sum() / sb.sum()

        point = {v: est(per_v[v]) for v in vs}
        gm = float(np.exp(np.mean(np.log(list(point.values())))))
        boots = []
        for _ in range(2000):
            vv = rng.choice(vs, len(vs), replace=True); logs = []
            for v in vv:
                pv = per_v[v]
                if stat == "p90":
                    P, w = pv; uw = np.unique(w); pick = rng.choice(uw, len(uw), replace=True)
                    idx = np.concatenate([np.where(w == x)[0] for x in pick])
                    logs.append(np.log(np.quantile(P[a].to_numpy()[idx], 0.9) / np.quantile(P[b].to_numpy()[idx], 0.9)))
                else:
                    sa, sb = pv; i = rng.integers(0, len(sa), len(sa))
                    logs.append(np.log(sa[i].sum() / sb[i].sum()))
            boots.append(np.exp(np.mean(logs)))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        k = sum(r < 1 for r in point.values())
        nw = sum(len(per_v[v][0]) if stat != "p90" else len(np.unique(per_v[v][1])) for v in vs)
        out.append({"comparison": label, "subset": subset, "vessels": len(vs), "windows": nw,
                    "ratio": round(gm, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                    "A_better_vessels": f"{k}/{len(vs)}", "sign_p": round(sign_p(k, len(vs)), 4)})
    return out


def guarded(df):
    g = df.method.str.endswith("_g")
    return pd.concat([df[~g & ~df.method.str.startswith("saits")], df[g].assign(method=df[g].method.str[:-2])])


rows = []
k16 = lambda d: d[d.gap.isin([16, 32])]
u9 = k16(pd.read_parquet(RES / "u9.parquet"))
mk9 = MAN / "alpha_u9_manifest.json"
for scen in ("hard", "single"):
    d = u9[u9.scenario == scen]
    rows += compare(d, "svs", "ridge5", mk9, f"U9 {scen}: svs / ridge5")
    rows += compare(d, "svs", "linear", mk9, f"U9 {scen}: svs / linear")
    rows += compare(d, "svs", "svs_noSSL", mk9, f"U9 {scen}: svs / svs_noSSL")
for name, mf in (("u8__gamma", MAN / "gamma_u5_manifest.json"), ("u8__alpha", MAN / "alpha_manifest.json")):
    d = k16(pd.read_parquet(RES / f"{name}.parquet"))
    h = d[d.scenario == "hard"]
    rows += compare(h, "ridge5", "saits_fleet", mf, f"{name} hard: ridge5 / saits_fleet")
    rows += compare(h, "saits_fleet", "linear", mf, f"{name} hard: saits_fleet / linear")
    rows += compare(h, "saits_fleet", "saits_indomain", mf, f"{name} hard: saits_fleet / saits_indomain")
u5 = guarded(k16(pd.read_parquet(RES / "u5.parquet")))
s5 = u5[u5.scenario == "single"]
mf5 = MAN / "gamma_u5_manifest.json"
rows += compare(s5, "saits_fleet", "saits_indomain", mf5, "U5 single: fleet / in-domain (guarded)")
rows += compare(s5, "saits_fleetft", "saits_small", mf5, "U5 single: fleet+FT / small (guarded)")
# U2I stored no window index -> Alpha U2H (same DAPT, window index kept) stands in for the DAPT claims
u2h = k16(pd.read_parquet(RES / "u2h.parquet"))
rows += compare(u2h, "moment_dapt", "linear", MAN / "alpha_manifest.json", "U2H Alpha: DAPT / linear (mean)")
rows += compare(u2h, "moment_dapt", "linear", MAN / "alpha_manifest.json", "U2H Alpha: DAPT / linear (p90)", stat="p90")
T = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(T.to_string(index=False))
T.to_csv(ROOT / "m5_reanalysis.csv", index=False)
