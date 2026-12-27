"""RV1-3 verdict and figure: error of the scratch-trained controls by training budget.

    python -m explore.rv1_budget_verdict results/runs/rv1_budget results_explore Paper/Manuscript_v2_r1/figures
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

RUNS, R, FIG = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rng = np.random.default_rng(2703)
lines = []


def say(s=""):
    print(s); lines.append(s)


def ratio(df, a, b, n=2000):
    rng = np.random.default_rng(2703)                 # same resamples for every comparison
    per = {}
    for v, part in df.groupby("vessel"):
        P = part.pivot_table(index=["window", "channel", "gap"], columns="method", values="err")
        g = P[[a, b]].dropna().groupby(level="window").sum()
        per[v] = (g[a].to_numpy(), g[b].to_numpy())
    vs = sorted(per)
    pt = np.array([per[v][0].sum() / per[v][1].sum() for v in vs])
    bs = []
    for _ in range(n):
        lg = []
        for v in rng.choice(vs, len(vs)):
            sa, sb = per[v]; i = rng.integers(0, len(sa), len(sa))
            lg.append(np.log(sa[i].sum() / sb[i].sum()))
        bs.append(np.exp(np.mean(lg)))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(np.exp(np.log(pt).mean())), float(lo), float(hi), int((pt > 1).sum()), len(pt)


rows, hist = [], {}
for d in sorted(RUNS.iterdir(), key=lambda p: (p.name.split("_")[0], int(p.name.split("_")[1].rstrip("k")))):
    f = d / "series_errors.parquet"
    if not f.exists():
        continue
    df = pd.read_parquet(f); v = json.loads((d / "val.json").read_text()); hist[d.name] = v
    size, steps = d.name.split("_")[0], int(d.name.split("_")[1].rstrip("k")) * 1000
    best = min(v["hist"], key=lambda h: h[1]); last = v["hist"][-1]
    say(f"\n== {d.name}: {v['params'] / 1e6:.1f} M parameters, {v['n_train']} training and {v['n_val']} validation series; "
        f"best validation loss {best[1]:.4f} at step {best[0]}, last {last[1]:.4f} at step {last[0]}")
    say("   validation curve: " + ", ".join(f"{s_ // 1000}k {l_:.4f}" for s_, l_ in v["hist"]))
    for sc, name in (("single", "one tag"), ("hard", "companions")):
        s = df[df.scenario == sc]
        r, lo, hi, nw, n = ratio(s, "scratch", "chronos2_cov")
        r5, lo5, hi5, nw5, _ = ratio(s, "scratch", "ridge5")
        say(f"   {name:10s} scratch / pretrained {r:.3f} [{lo:.3f}, {hi:.3f}] worse on {nw}/{n};  scratch / ridge5 {r5:.3f} [{lo5:.3f}, {hi5:.3f}] worse on {nw5}/{n}")
        rows.append({"run": d.name, "size": size, "steps": steps, "scenario": sc, "ratio": r, "lo": lo, "hi": hi, "worse": nw,
                     "ratio_ridge5": r5, "best_val": best[1], "best_step": best[0]})
RB = R / "rv1" / "robustness.parquet"                   # descriptive: against the within-window regressions on ten tags
if RB.exists():
    K = ["vessel", "scenario", "gap", "window", "channel"]
    rb = pd.read_parquet(RB); rb = rb[rb.method.isin(["ridge10", "krr10", "gbm10"])]
    say("\nDESCRIPTIVE (not registered): scratch against the regressions on ten tags, same series")
    for d in sorted(RUNS.iterdir(), key=lambda p: (p.name.split("_")[0], int(p.name.split("_")[1].rstrip("k")))):
        if not (d / "series_errors.parquet").exists():
            continue
        df = pd.read_parquet(d / "series_errors.parquet"); df = df[df.method == "scratch"][K + ["method", "err"]]
        keys = df[K].merge(rb[K].drop_duplicates(), on=K)
        both = pd.concat([df.merge(keys, on=K), rb[K + ["method", "err"]].merge(keys, on=K)])
        for sc, name in (("single", "one tag"), ("hard", "companions")):
            s = both[both.scenario == sc]
            say(f"   {d.name:12s} {name:10s} " + ";  ".join(
                "scratch / {} {:.3f} [{:.3f}, {:.3f}] worse on {}/{}".format(m, *ratio(s, "scratch", m)) for m in ("ridge10", "krr10", "gbm10")))
T = pd.DataFrame(rows); T.to_csv(R / "rv1" / "budget.csv", index=False)
say("\nEXPECTATION RV1-3 (best budget of each size: ratio >= 1.20 in both scenarios, worse on >= 6 of 8)")
for size, g in T.groupby("size"):
    b = g.loc[g.groupby("scenario").ratio.idxmin()]
    say(f"  {size}: " + "; ".join(f"{r.scenario} best {r.run} {r.ratio:.3f} worse on {r.worse}/8" for r in b.itertuples()))
(R / "verdicts" / "rv1_budget.txt").write_text("\n".join(lines) + "\n")

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
col = {"small": "#E64B35", "full": "#3C5488"}; lab = {"small": "5.2 M parameters", "full": "120 M parameters"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for name, v in hist.items():
    size = name.split("_")[0]; h = np.array(v["hist"])
    longest = max(int(k.split("_")[1].rstrip("k")) for k in hist if k.startswith(size))
    ax[0].plot(h[:, 0] / 1000, h[:, 1], "-o", ms=2.5, lw=1.1, color=col[size], alpha=1.0 if name.endswith(f"_{longest}k") else 0.45)
ax[0].set_xscale("log"); ax[0].set_xticks([2, 20, 200, 1000]); ax[0].set_xticklabels(["2", "20", "200", "1000"]); ax[0].set_xlabel("Training step, thousands"); ax[0].set_ylabel("Validation loss")
for size, g in T.groupby("size"):
    for sc, ls, mk in (("single", "-", "o"), ("hard", "--", "s")):
        x = g[g.scenario == sc].sort_values("steps")
        ax[1].errorbar(x.steps / 1000 * (0.96 if sc == "single" else 1.04), x.ratio, yerr=[x.ratio - x.lo, x.hi - x.ratio], fmt=mk, ls=ls, ms=4, lw=1.1, capsize=2, color=col[size],
                       label=f"{lab[size]}, {'one tag' if sc == 'single' else 'tag and companions'}")
ax[1].axhline(1.0, color="#00A087", lw=1.0); ax[1].set_xscale("log")
ax[1].set_xticks(sorted(T.steps.unique() / 1000)); ax[1].set_xticklabels([f"{int(s_)}" for s_ in sorted(T.steps.unique() / 1000)]); ax[1].minorticks_off()
ax[1].set_xlabel("Training budget, thousand steps"); ax[1].set_ylabel("Error relative to pretrained model")
ax[0].text(-0.2, 1.0, "a", transform=ax[0].transAxes, va="top", fontweight="bold"); ax[1].text(-0.2, 1.0, "b", transform=ax[1].transAxes, va="top", fontweight="bold")
h_, l_ = ax[1].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(FIG / "fig6_budget.pdf"); fig.savefig(FIG / "fig6_budget.png", dpi=200)
