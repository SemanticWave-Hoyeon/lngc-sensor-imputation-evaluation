"""Selection of the example window of Fig. 2 (example_fig.py): among the evaluation windows of one vessel in
which all displayed tags are fully observed and the target varies over the gap (standard deviation over the
16-min gap at least 5% of that over the window), the window at the median ratio of the Chronos-2 + covariates
error to the linear-interpolation error is chosen (tag-and-companions scenario, 16-min centred gap).
Result for Gamma-2, target ME1 shaft power: 92 eligible windows, median ratio 0.575, window 96.

    python explore/example_window.py
"""
import json, sys
import numpy as np
from chronos import Chronos2Pipeline
from pathlib import Path
ROOT = Path.cwd(); sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from explore.common import CHRONOS2  # noqa: E402
from explore.impute_u12 import c2_fill, cov_set, zstat
from explore.impute_u8 import corr_rows
D = Path("data/u10_windows"); man = json.loads((D / "manifest.json").read_text())
v = "Gamma-2"; names = man["vessels"][v]["channels"]; W = np.load(D / f"{v}.npy")
SHOW = ["/Navigation/Draft/Aft","/Navigation/Draft/Fore","/Navigation/GPS1/Sog","/Weather/Wind/Speed","/Weather/Wind/Angle","/Engine/MainEngine1/Load","/Engine/MainEngine1/Shaft/Speed","/Engine/MainEngine1/Shaft/Power","/Engine/MainEngine1/Shaft/Torque","/Engine/MainEngine1/FuelGas/Flow/MassFlow","/Engine/MainEngine2/Shaft/Power","/Engine/GeneratorEngine1/Power"]
cols = [names.index(n) for n in SHOW]; t = names.index("/Engine/MainEngine1/Shaft/Power")
L, G, K = 512, 16, 10; s0 = (L//2 - G//2)//8*8; gap = np.zeros(L, bool); gap[s0:s0+G] = True
pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cpu")
res = []
for w in range(len(W)):
    X = W[w].astype(np.float64); O = np.isfinite(X)
    if not O[cols].all(): continue
    if np.nanstd(X[t]) < 1e-6 or np.std(X[t, gap]) < 0.05 * np.nanstd(X[t]): continue
    vm = O[t] & ~gap; r = corr_rows(X, t, vm); hid = r >= 0.95; hid[t] = True
    cand = ~hid & O[:, gap].all(1)
    m, s = np.nanmedian(X[t, vm]), np.nanstd(X[t, vm]); z = (X[t] - m) / s
    lin = np.interp(np.arange(s0, s0+G), [s0-1, s0+G], [z[s0-1], z[s0+G]])
    top = cov_set(X, t, vm, cand, K); cm, cs = zstat(X[top], np.isfinite(X[top]) & ~gap[None, :])
    Cz = np.clip((X[top]-cm)/cs, -10, 10).astype(np.float32)
    c2 = c2_fill(pipe, [(np.where(vm, z, np.nan).astype(np.float32), Cz, s0)], G, K)[0]
    zv = z[vm]; lo, hi = zv.min(), zv.max(); c2 = np.clip(c2, lo-(hi-lo), hi+(hi-lo))
    res.append((np.abs(c2 - z[gap]).mean() / np.abs(lin - z[gap]).mean(), w))
res.sort(); r = np.array([x for x, _ in res])
print("windows", len(res), "median ratio", np.median(r).round(3), "geo-mean of window ratios", np.exp(np.log(r).mean()).round(3))
mid = res[len(res)//2]; print("median window", mid, "neighbours", res[len(res)//2-2:len(res)//2+3])
