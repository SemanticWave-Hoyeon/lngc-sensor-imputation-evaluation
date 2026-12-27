"""Example figure: one evaluation window with a masked gap, filled by Chronos-2 with covariates and by
linear interpolation (tag-and-companions scenario, 16-min centred gap, U10/U12 procedure).

Values are normalised per tag by the median and standard deviation of the visible minutes; the error is
|prediction - truth| in these units. Vessel and tag names are anonymised.

    python explore/example_fig.py data/u10_windows <out dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from chronos import Chronos2Pipeline   # import before the experiment modules (avoids a torch crash on macOS)
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from explore.common import CHRONOS2  # noqa: E402
from explore.impute_u12 import c2_fill, cov_set, zstat  # noqa: E402
from explore.impute_u8 import corr_rows  # noqa: E402

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
VESSEL, WINDOW = "Gamma-2", 96   # window at this vessel's median Chronos-2/linear error ratio (92 eligible windows, median 0.58)
L, G, K, R_TH = 512, 16, 10, 0.95
TARGET = "/Engine/MainEngine1/Shaft/Power"
SHOW = [("/Navigation/Draft/Aft", "Draft aft"), ("/Navigation/Draft/Fore", "Draft fore"),
        ("/Navigation/GPS1/Sog", "Speed over ground"), ("/Weather/Wind/Speed", "Wind speed"),
        ("/Weather/Wind/Angle", "Wind angle"), ("/Engine/MainEngine1/Load", "Engine 1 load"),
        ("/Engine/MainEngine1/Shaft/Speed", "Shaft 1 speed"), (TARGET, "Shaft 1 power"),
        ("/Engine/MainEngine1/Shaft/Torque", "Shaft 1 torque"),
        ("/Engine/MainEngine1/FuelGas/Flow/MassFlow", "Engine 1 fuel flow"),
        ("/Engine/MainEngine2/Shaft/Power", "Shaft 2 power"), ("/Engine/GeneratorEngine1/Power", "Generator 1 power")]

man = json.loads((D / "manifest.json").read_text())
names = man["vessels"][VESSEL]["channels"]
X = np.load(D / f"{VESSEL}.npy", mmap_mode="r")[WINDOW].astype(np.float64)
O = np.isfinite(X)
t = names.index(TARGET)
s0 = (L // 2 - G // 2) // 8 * 8
gap = np.zeros(L, bool); gap[s0:s0 + G] = True
vm = O[t] & ~gap
r = corr_rows(X, t, vm)
hidden = r >= R_TH; hidden[t] = True                 # target and its companions are hidden over the gap
cand = ~hidden & O[:, gap].all(1)

# normalisation by visible statistics (as in the evaluation)
med = np.nanmedian(np.where(O & ~(hidden[:, None] & gap[None, :]), X, np.nan), 1)
sd = np.nanstd(np.where(O & ~(hidden[:, None] & gap[None, :]), X, np.nan), 1)
sd = np.where(sd > 1e-9, sd, 1.0)
Z = (X - med[:, None]) / sd[:, None]
z = np.where(O[t], Z[t], 0.0).astype(np.float32)

# linear interpolation
lin = np.interp(np.arange(s0, s0 + G), [s0 - 1, s0 + G], [z[s0 - 1], z[s0 + G]])

# Chronos-2 with the K most correlated still-visible tags as known covariates (forward/backward blend)
pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cpu")
top = cov_set(X, t, vm, cand, K)
cm, cs = zstat(X[top], np.isfinite(X[top]) & ~gap[None, :])
Cz = np.clip((X[top] - cm) / cs, -10, 10).astype(np.float32)
zt = np.where(vm, z, np.nan).astype(np.float32)
c2 = c2_fill(pipe, [(zt, Cz, s0)], G, K)[0].astype(np.float64)
zv = z[vm]; lo, hi = zv.min(), zv.max(); w = hi - lo
c2 = np.clip(c2, lo - w, hi + w)                     # range guard
truth = z[gap]
e_c2, e_lin = np.abs(c2 - truth), np.abs(lin - truth)
print(f"MAE (normalised): Chronos-2 + cov {e_c2.mean():.3f}, linear {e_lin.mean():.3f}")
print("covariates:", [names[i] for i in top])
print("hidden companions shown:", [lab for n, lab in SHOW if hidden[names.index(n)] and n != TARGET])

# ------------------------------------------------------------------ figure
rows = np.arange(s0 - 2, s0 + G + 1, 2)              # 10 rows, 2-min spacing, one visible row on each side
cols = [names.index(n) for n, _ in SHOW]
labels = [lab for _, lab in SHOW]
GREY, HID, INK = "#E8E8E4", "#B8B8B2", "#0b0b0b"
cmap = LinearSegmentedColormap.from_list("err", ["#FFFFFF", "#F39B7F", "#E64B35", "#7E1F12"])
vmax = max(1.0, float(np.ceil(max(e_c2.max(), e_lin.max()) * 2) / 2))
norm = Normalize(0, vmax)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.6))
panels = [("a", None, None), ("b", c2, e_c2), ("c", lin, e_lin)]
for ax, (letter, pred, err) in zip(axes, panels):
    for i, m in enumerate(rows):
        for j, c in enumerate(cols):
            masked = hidden[c] and gap[m]
            if masked and c == t and pred is not None:
                k = m - s0
                ax.add_patch(Rectangle((j, i), 1, 1, fc=cmap(norm(err[k])), ec="white", lw=1.2))
                col = "white" if norm(err[k]) > 0.55 else INK
                ax.text(j + 0.5, i + 0.38, f"{pred[k]:.2f}", ha="center", va="center", fontsize=6.6, fontweight="bold", color=col)
                ax.text(j + 0.5, i + 0.72, f"{truth[k]:.2f}", ha="center", va="center", fontsize=5.4, color=col, style="italic")
            elif masked:
                ax.add_patch(Rectangle((j, i), 1, 1, fc=HID, ec="white", lw=1.2, hatch="////" if c != t else None))
                ax.text(j + 0.5, i + 0.5, "masked", ha="center", va="center", fontsize=5.4, color=INK)
            else:
                ax.add_patch(Rectangle((j, i), 1, 1, fc=GREY, ec="white", lw=1.2))
                ax.text(j + 0.5, i + 0.5, f"{Z[c, m]:.2f}", ha="center", va="center", fontsize=6.2, color=INK)
    ax.add_patch(Rectangle((cols.index(t), 1), 1, 8, fill=False, ec=INK, lw=1.4))
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(rows), 0)
    ax.set_yticks(np.arange(len(rows)) + 0.5); ax.set_yticklabels([f"{m - s0:+d}" for m in rows], fontsize=6.5)
    ax.set_ylabel("Minute relative to gap start", fontsize=7)
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels(labels if letter == "c" else [], rotation=35, ha="right", fontsize=6.8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(-0.075, 1.0, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    if pred is not None:
        ax.text(1.0, 1.01, f"mean absolute error {err.mean():.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
fig.subplots_adjust(hspace=0.12, right=0.9)
from matplotlib.patches import Patch  # noqa: E402
fig.legend(handles=[Patch(fc=GREY, ec="none", label="observed"), Patch(fc=HID, ec="none", label="masked target"),
                    Patch(fc=HID, ec="white", hatch="////", label="masked companion, not evaluated"),
                    Patch(fc=cmap(0.6), ec="none", label="imputed: bold = prediction, italic = actual value")],
           loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.035))
cax = fig.add_axes([0.92, 0.12, 0.012, 0.48])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
cb.set_label("Absolute error, normalised units", fontsize=7); cb.ax.tick_params(labelsize=6.5)
fig.savefig(OUT / "figures" / "fig0_example.pdf"); fig.savefig(OUT / "figures" / "fig0_example.png"); plt.close(fig)
