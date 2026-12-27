"""Figures, tables and the numbers quoted in the v2 manuscript, computed from results_explore/.

    python explore/paper_figs.py results_explore <out dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
S, MAN = ROOT / "series", ROOT / "manifests"
FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
TAB = OUT.parent / (OUT.name + "_internal") / "tables"; TAB.mkdir(parents=True, exist_ok=True)   # CSVs keep real vessel names: outside the submission folder
L = 512
rng = np.random.default_rng(0)

# reference palette (light), fixed order; gray for the reference baseline
# NPG palette (user house style): no titles, legend below the plot
C = {"ship": "#B09C85", "base": "#7E6148", "reg": "#3C5488", "ssl": "#E64B35", "fm": "#00A087", "sel": "#8491B4", "other": "#4DBBD5"}
FAMLAB = {"base": "classical", "reg": "training-free regression", "ssl": "self-supervised on ship data",
          "fm": "pretrained foundation model", "sel": "self-validated selection",
          "ship": "trained on ship data from random weights"}
from matplotlib.lines import Line2D


def corner(ax, letter):
    ax.text(0.0, 1.02, f"{letter}", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def fam_legend(fig, fams, ncol=5):
    fig.legend(handles=[Line2D([], [], marker="o", ls="-", lw=2, color=C[f], label=FAMLAB[f]) for f in fams],
               loc="lower center", ncol=ncol, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

NAMES = {"linear": "Linear interpolation", "kalman_ll": "Kalman smoother", "ridge5": "Within-window ridge",
         "saits_fleet": "SAITS, fleet-trained (SSL)", "moment_small": "MOMENT-small, ship DAPT (SSL)",
         "moment_dapt": "MOMENT-small, ship DAPT (SSL)", "moment_large_dapt": "MOMENT-large, ship DAPT (SSL)",
         "chronos2_uni": "Chronos-2, zero-shot", "chronos2_cov": "Chronos-2 + covariates, zero-shot",
         "chronos2_ft_cov": "Chronos-2 + cov., LoRA on ships", "chronos2_fullft_cov": "Chronos-2 + cov., full FT on ships",
         "chronos2_scratch_cov": "Chronos-2 arch., ship data only", "svs": "Self-validated selection"}
FAM = {"linear": "base", "kalman_ll": "base", "ridge5": "reg", "saits_fleet": "ssl", "moment_small": "ssl",
       "moment_dapt": "ssl", "moment_large_dapt": "ssl", "chronos2_uni": "fm", "chronos2_cov": "fm",
       "chronos2_ft_cov": "fm", "chronos2_fullft_cov": "fm", "chronos2_scratch_cov": "ssl", "svs": "sel"}
KEYS = ["vessel", "window", "channel", "gap", "scenario"]


def nonoverlap_ok(df, man):
    return df


def cluster(df, a, b, n_boot=2000):
    """Geometric mean over vessels of mean-error ratio a/b; 95% CI by two-stage bootstrap
    (vessels, then windows within vessel)."""
    per = {}
    for v, part in df.groupby("vessel"):
        P = part.pivot_table(index=["window", "channel", "gap", "scenario"], columns="method", values="err")
        if a not in P or b not in P:
            continue
        P = P[[a, b]].dropna()
        g = P.groupby(level="window").sum()
        per[v] = (g[a].to_numpy(), g[b].to_numpy())
    vs = sorted(per)
    pt = {v: per[v][0].sum() / per[v][1].sum() for v in vs}
    gm = float(np.exp(np.mean(np.log(list(pt.values())))))
    boots = []
    for _ in range(n_boot):
        logs = []
        for v in rng.choice(vs, len(vs)):
            sa, sb = per[v]; i = rng.integers(0, len(sa), len(sa))
            logs.append(np.log(sa[i].sum() / sb[i].sum()))
        boots.append(np.exp(np.mean(logs)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"ratio": gm, "lo": lo, "hi": hi, "better": int(sum(r < 1 for r in pt.values())), "n": len(vs), "per_vessel": pt}


def load():
    u12 = pd.read_parquet(S / "u12.parquet")
    u10 = pd.read_parquet(S / "u10_mean.parquet")
    u10x = u10[u10.method.isin(["svs", "saits_fleet"])].drop(columns=[c for c in ["pick", "best_r_vis", "tag", "mae_native"] if c in u10])
    fresh = pd.concat([u12, u10x[u12.columns.intersection(u10x.columns)]], ignore_index=True)
    k13 = pd.read_parquet(S / "u13a.parquet")
    u9 = pd.read_parquet(S / "u9.parquet")
    k9 = u9[u9.method.isin(["svs", "saits_fleet"])][k13.columns.intersection(u9.columns)]
    alpha = pd.concat([k13, k9], ignore_index=True)
    out = pd.read_parquet(S / "u13b.parquet").assign(scenario="outage")
    u14 = pd.read_parquet(S / "u14.parquet")
    return fresh, alpha, out, u14, u10


fresh, alpha, outg, u14, u10 = load()
NUM = {}

# ------------------------------------------------------------- main comparison table + figure 2
rows = []
specs = [("Beta+Gamma fresh, single", fresh[fresh.scenario == "single"],
          ["ridge5", "saits_fleet", "moment_small", "moment_large_dapt", "chronos2_uni", "chronos2_cov", "svs"]),
         ("Beta+Gamma fresh, hard", fresh[fresh.scenario == "hard"],
          ["ridge5", "saits_fleet", "moment_small", "moment_large_dapt", "chronos2_uni", "chronos2_cov", "svs"]),
         ("Alpha fresh, single", alpha[alpha.scenario == "single"], ["ridge5", "saits_fleet", "moment_small", "chronos2_uni", "chronos2_cov", "svs"]),
         ("Alpha fresh, hard", alpha[alpha.scenario == "hard"], ["ridge5", "saits_fleet", "moment_small", "chronos2_uni", "chronos2_cov", "svs"]),
         ("Realistic outages", outg, ["kalman_ll", "moment_dapt", "chronos2_uni", "svs"])]
for label, df, meths in specs:
    for m in meths:
        r = cluster(df, m, "linear"); rows.append({"setting": label, "method": m, **{k: r[k] for k in ("ratio", "lo", "hi", "better", "n")}})
T = pd.DataFrame(rows); T.to_csv(TAB / "main_vs_linear.csv", index=False)

ORDER2 = ["chronos2_cov", "svs", "ridge5", "chronos2_uni", "kalman_ll", "saits_fleet", "moment_large_dapt", "moment_small"]
SHORT = {"chronos2_cov": "Chronos-2 + covariates, zero-shot", "svs": "Self-validated selection", "ridge5": "Within-window ridge",
         "chronos2_uni": "Chronos-2, zero-shot", "kalman_ll": "Kalman smoother", "saits_fleet": "SAITS, fleet-trained",
         "moment_large_dapt": "MOMENT-large + ship DAPT", "moment_small": "MOMENT-small + ship DAPT"}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, lab, ttl in zip(axes, ["Beta+Gamma fresh, single", "Beta+Gamma fresh, hard", "Realistic outages"],
                        ["(a) One tag missing", "(b) Tag and companions missing", "(c) Real-length logger outages"]):
    t = T[T.setting == lab].copy()
    t["m2"] = t.method.replace({"moment_dapt": "moment_small"})
    for _, r in t.iterrows():
        i = ORDER2.index(r.m2); col = C[FAM[r.method]]
        ax.plot([r.lo, r.hi], [i, i], color=col, lw=2.2, solid_capstyle="round")
        ax.plot(r.ratio, i, "o", ms=6, color=col, mec="white", mew=1.5)
    ax.axvline(1, color=C["base"], lw=1, ls="--")
    ax.set_xlim(0.45, 1.3); ax.set_xticks([0.5, 0.75, 1.0, 1.25])
    corner(ax, ttl[1]); ax.set_xlabel(ttl[4:] + "\nerror / linear interpolation", fontsize=7)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(ORDER2))); axes[0].set_yticklabels([SHORT[m] for m in ORDER2], fontsize=7)
axes[0].invert_yaxis()
fam_legend(fig, ["base", "reg", "ssl", "fm", "sel"])
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "fig2_main.pdf"); fig.savefig(FIG / "fig2_main.png"); plt.close(fig)

# ------------------------------------------------------------- vs ridge5 and vs selection (headline numbers)
head = []
for label, df in (("Beta+Gamma single", fresh[fresh.scenario == "single"]), ("Beta+Gamma hard", fresh[fresh.scenario == "hard"]),
                  ("Alpha single", alpha[alpha.scenario == "single"]), ("Alpha hard", alpha[alpha.scenario == "hard"])):
    for a, b in (("chronos2_cov", "ridge5"), ("chronos2_cov", "svs"), ("chronos2_cov", "chronos2_uni"), ("svs", "ridge5"),
                 ("ridge5", "saits_fleet"), ("chronos2_uni", "moment_small")):
        r = cluster(df, a, b); head.append({"setting": label, "a": a, "b": b, **{k: r[k] for k in ("ratio", "lo", "hi", "better", "n")}})
for a, b in (("chronos2_uni", "linear"), ("chronos2_uni", "svs"), ("svs", "linear")):
    r = cluster(outg, a, b); head.append({"setting": "Realistic outages", "a": a, "b": b, **{k: r[k] for k in ("ratio", "lo", "hi", "better", "n")}})
H = pd.DataFrame(head); H.to_csv(TAB / "headline_pairs.csv", index=False)

# ------------------------------------------------------------- figure 3: what drives the gain (U12 + U14, hard + single)
w = u14.copy()
sm = pd.read_parquet(ROOT / "r08" / "u14__arch_vs_pretrain_small.parquet")       # R08X tuned small scratch, seed 1414
sm = sm[sm.method.isin(["chronos2_cov", "c2small_scratch_s1414"])].replace({"method": {"c2small_scratch_s1414": "c2small_scratch"}})
FAM["c2small_scratch"] = "ship"; FAM["chronos2_scratch_cov"] = "ship"
pairs = [("chronos2_scratch_cov", "Chronos-2 architecture, trained on ship data only"),
         ("c2small_scratch", "Chronos-2 arch., 1/20 size, tuned, ship data only"),
         ("moment_large_dapt", "MOMENT-large + ship DAPT"), ("moment_small", "MOMENT-small + ship DAPT"),
         ("ridge5", "Within-window ridge, no training"),
         ("chronos2_uni", "Pretrained Chronos-2, no covariates"),
         ("chronos2_ft_cov", "Pretrained Chronos-2 + cov., LoRA on ships"),
         ("chronos2_fullft_cov", "Pretrained Chronos-2 + cov., full FT on ships")]
res3 = {}
for sc in ("hard", "single"):
    a12 = fresh[fresh.scenario == sc]; a14 = w[w.scenario == sc]
    res3[sc] = {}
    for m, _ in pairs:
        src = a14 if m in ("chronos2_scratch_cov", "chronos2_fullft_cov") else (sm[sm.scenario == sc] if m == "c2small_scratch" else a12)
        res3[sc][m] = cluster(src, m, "chronos2_cov")
fig, ax = plt.subplots(figsize=(6.0, 3.7))
y = np.arange(len(pairs))
for j, (sc, mk, off) in enumerate((("hard", "o", -0.15), ("single", "s", 0.15))):
    for i, (m, lab) in enumerate(pairs):
        r = res3[sc][m]; col = C[FAM.get(m, "reg")] if m != "ridge5" else C["reg"]
        ax.plot([r["lo"], r["hi"]], [i + off] * 2, color=col, lw=2, solid_capstyle="round")
        ax.plot(r["ratio"], i + off, mk, ms=5.5, color=col, mec="white", mew=1.2, label=None)
ax.axvline(1, color=C["base"], lw=1, ls="--")
ax.set_yticks(y); ax.set_yticklabels([l for _, l in pairs], fontsize=7)
ax.set_xlabel("Error / zero-shot pretrained Chronos-2 with covariates", fontsize=7)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, label="tag and companions missing"),
                   Line2D([], [], marker="s", ls="", color=INK2, label="one tag missing")]
          + [Line2D([], [], marker="o", ls="-", lw=2, color=C[f], label=FAMLAB[f]) for f in ("reg", "ssl", "ship", "fm")],
          fontsize=6.5, loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=3)
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "fig3_drivers.pdf"); fig.savefig(FIG / "fig3_drivers.png"); plt.close(fig)
pd.DataFrame([{"scenario": sc, "method": m, **{k: v for k, v in r.items() if k != "per_vessel"}} for sc in res3 for m, r in res3[sc].items()]).to_csv(TAB / "drivers_vs_chronos2cov.csv", index=False)

# ------------------------------------------------------------- figure 4: by best visible correlation (hard, fresh Beta+Gamma)
br = u10[(u10.method == "linear")][KEYS + ["best_r_vis"]]
f4 = fresh[fresh.scenario == "hard"].merge(br, on=KEYS)
f4["stratum"] = pd.cut(f4.best_r_vis, [-0.01, 0.5, 0.9, 0.9505, 1.01], labels=["<0.5", "0.5–0.9", "0.9–0.95", "≥0.95"])
meth4 = ["ridge5", "saits_fleet", "moment_small", "chronos2_uni", "chronos2_cov"]
tt = f4.groupby(["stratum", "vessel", "method"], observed=True).err.mean().unstack()
rat = tt[meth4].div(tt["linear"], axis=0).groupby("stratum", observed=True).mean()
share = f4[f4.method == "linear"].stratum.value_counts(normalize=True)
rat.assign(share=share).to_csv(TAB / "strata_hard.csv")
fig, ax = plt.subplots(figsize=(4.6, 3.4))
x = np.arange(len(rat))
for m in meth4:
    col = {"ridge5": C["reg"], "saits_fleet": C["ssl"], "moment_small": "#F39B7F", "chronos2_uni": "#91D1C2", "chronos2_cov": C["fm"]}[m]
    ax.plot(x, rat[m].to_numpy(), "-o", lw=2, ms=6, color=col, mec="white", mew=1.2)

ax.axhline(1, color=C["base"], lw=1, ls="--")
ax.set_xticks(x); ax.set_xticklabels([f"{s}\n{share[s]:.0%} of series" for s in rat.index], fontsize=7)
ax.set_xlabel("Best |r| of a still-visible tag with the target, visible minutes only", fontsize=7)
ax.set_ylabel("Error relative to linear", fontsize=7); ax.set_xlim(-0.2, len(x) - 0.8)
ax.legend([NAMES[m].replace(" (SSL)", "") for m in meth4], fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
fig.tight_layout(); fig.savefig(FIG / "fig4_strata.pdf"); fig.savefig(FIG / "fig4_strata.png"); plt.close(fig)

# ------------------------------------------------------------- figure 5: per-vessel replication (hard)
pv = []
for fleet, df in (("Alpha", alpha[alpha.scenario == "hard"]), ("Beta/Gamma", fresh[fresh.scenario == "hard"])):
    r = cluster(df, "chronos2_cov", "ridge5", n_boot=200)
    man = json.loads((MAN / "u10_manifest.json").read_text())["vessels"]
    for v, x_ in r["per_vessel"].items():
        fl = "Alpha" if fleet == "Alpha" else man[v]["fleet"].capitalize()
        pv.append({"vessel": v, "fleet": fl, "ratio": x_})
PV = pd.DataFrame(pv).sort_values(["fleet", "ratio"]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
DISP = {"Alpha": "Alpha", "Beta": "Beta", "Gamma": "Gamma"}          # display names of the fleets
PV["fleet"] = PV.fleet.map(DISP)
fc = {"Alpha": "#4DBBD5", "Beta": "#E64B35", "Gamma": "#3C5488"}
for i, r in enumerate(PV.itertuples()):
    ax.plot([1, r.ratio], [i, i], color=GRID, lw=1.5)
    ax.plot(r.ratio, i, "o", ms=6, color=fc[r.fleet], mec="white", mew=1.2)
ax.axvline(1, color=C["base"], lw=1, ls="--")
PV["label"] = PV.groupby("fleet").cumcount().add(1).astype(str)
PV["label"] = PV.fleet + "-" + PV.label
ax.set_yticks(range(len(PV))); ax.set_yticklabels(PV.label, fontsize=6.5)
ax.set_xlabel("Chronos-2 + covariates error / within-window ridge error", fontsize=7)
PV.to_csv(TAB / "per_vessel_c2_vs_ridge.csv", index=False)          # internal: maps labels to vessels
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in fc.items()], fontsize=6.5,
          loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3)
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "fig5_vessels.pdf"); fig.savefig(FIG / "fig5_vessels.png"); plt.close(fig)

# ------------------------------------------------------------- figure 1: real gap structure
# R08 re-analysis (explore/real_gaps2.py): full minute timeline, runs > 30 days = no data delivered, excluded
rg2 = pd.read_csv(ROOT / "r08" / "real_gaps2_runs.csv"); rg2 = rg2[rg2.len <= 30 * 1440]
rg = {fl: {"lengths": rg2[rg2.fleet == fl].len.to_numpy()} for fl in ("gamma", "beta")}
bins = [(1, 1, "1"), (2, 3, "2–3"), (4, 16, "4–16"), (17, 160, "17–160"), (161, 10 ** 9, ">160")]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
gs = []
for ax, fl in zip(axes, ("gamma", "beta")):
    x_ = np.array(rg[fl]["lengths"])
    ev = [((x_ >= a) & (x_ <= b)).mean() for a, b, _ in bins]
    mi = [x_[(x_ >= a) & (x_ <= b)].sum() / x_.sum() for a, b, _ in bins]
    gs.append({"fleet": fl, "events": len(x_), **{f"ev_{l}": e for (_, _, l), e in zip(bins, ev)}, **{f"min_{l}": m for (_, _, l), m in zip(bins, mi)}})
    xx = np.arange(len(bins))
    ax.bar(xx - 0.2, ev, 0.38, color="#3C5488", label="share of gap events")
    ax.bar(xx + 0.2, mi, 0.38, color="#E64B35", label="share of missing minutes")
    ax.set_xticks(xx); ax.set_xticklabels([l for _, _, l in bins], fontsize=7)
    corner(ax, "a" if fl == "gamma" else "b")
    ax.set_xlabel(f"Gap length, min - fleet {'Gamma' if fl == 'gamma' else 'Beta'}, {len(x_):,} gaps", fontsize=7)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Share", fontsize=7)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG / "fig1_gaps.pdf"); fig.savefig(FIG / "fig1_gaps.png"); plt.close(fig)
pd.DataFrame(gs).to_csv(TAB / "real_gaps.csv", index=False)

print(T.round(3).to_string(index=False)); print(H.round(3).to_string(index=False))
print(pd.read_csv(TAB / "drivers_vs_chronos2cov.csv").round(3).to_string(index=False))
print(rat.round(3).to_string()); print(share.round(3).to_dict()); print(PV.round(3).to_string(index=False))
