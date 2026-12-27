"""R13 local sensitivity checks on a subsample (CPU; exploratory, answers external review R-ext).

A. Companion threshold and context length (tag-and-companions scenario, U10/U12 draws, Beta+Gamma fresh data):
   companions hidden at |r| >= 0.90, 0.95 (registered) or 0.97; context 512 min (registered) or the central
   256 min. Methods: linear, within-window ridge (K = 5), Chronos-2 with K = 10 covariates (forward/backward
   blend, range guard). Error = mean |pred - truth| over the gap / std of the observed full 512-min window.
B. AR baseline under realistic outages (U11/U13b draws): AR(p) fitted by least squares on the 120 visible
   minutes on each side, forward and time-reversed backward forecasts blended linearly (as for Chronos-2).

    python explore/r13_sensitivity.py data/u10_windows results_explore
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline  # import before the experiment modules (avoids a torch crash on macOS)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from explore.common import CHRONOS2  # noqa: E402
from explore.common import protocol  # noqa: E402
from explore.impute_u8 import corr_rows, reg_fill  # noqa: E402
import explore.impute_u12 as U12  # noqa: E402
from explore.impute_u12 import c2_fill, cov_set, zstat  # noqa: E402

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("results")
ap.add_argument("--nwin", type=int, default=40); ap.add_argument("--device", default="cpu"); ap.add_argument("--parts", default="AB")
ap.add_argument("--tag", default="")
ARGS = ap.parse_args()
D, R = Path(ARGS.data), Path(ARGS.results)
L, K = 512, 10
P = protocol(); B = P["U10"]
man = json.loads((D / "manifest.json").read_text())
vessels = [v for v, i in man["vessels"].items() if i["channels"] and (D / f"{v}.npy").exists()]
N_WIN = ARGS.nwin
pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map=ARGS.device)


def blend_fill(x, vis, s0, g, ctx):
    """linear prediction over the gap"""
    return np.interp(np.arange(s0, s0 + g), [s0 - 1, s0 + g], [x[s0 - 1], x[s0 + g]])


# ------------------------------------------------------------------ A
rowsA = []
for v in (vessels if "A" in ARGS.parts else []):
    W = np.load(D / f"{v}.npy"); O = np.isfinite(W)
    drng = np.random.default_rng(int(B["draw_seed"]))
    with np.errstate(all="ignore"):
        rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
    for g in (16, 32):                                     # U10 draw procedure, identical draws
        s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
        pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
        pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
        usable = rule & O[:, :, gap1 | pl | pr].all(2)
        wi0 = np.where(usable.any(1))[0]
        cj0 = np.array([drng.choice(np.where(usable[i])[0]) for i in wi0], dtype=int)
        sel = np.linspace(0, len(wi0) - 1, min(N_WIN, len(wi0))).astype(int)
        for w, c in zip(wi0[sel], cj0[sel]):
            X = W[w].astype(np.float64); x = X[c]
            sfull = np.nanstd(x[O[w, c]])
            if not (sfull > 1e-9):
                continue
            for ctx in (512, 256):
                a0 = 0 if ctx == 512 else L // 2 - 128
                Xc, Oc = X[:, a0:a0 + ctx], O[w][:, a0:a0 + ctx]
                gs = gap1[a0:a0 + ctx]; sc = s0 - a0
                vm = Oc[c] & ~gs
                r = corr_rows(Xc, c, vm)
                truth = Xc[c, gs]
                lin = blend_fill(Xc[c], vm, sc, g, ctx)
                lo, hi = np.nanmin(Xc[c, vm]), np.nanmax(Xc[c, vm]); wd = hi - lo
                for th in (0.90, 0.95, 0.97):
                    hid = r >= th; hid[c] = True
                    cand = ~hid & Oc[:, gs].all(1)
                    p5, _ = reg_fill(Xc, c, gs, vm, cand, 5)
                    p5 = lin if p5 is None else np.clip(p5, lo - wd, hi + wd)
                    m, sd = np.nanmedian(Xc[c, vm]), np.nanstd(Xc[c, vm])
                    sd = sd if sd > 1e-9 else 1.0
                    z = np.where(vm, (Xc[c] - m) / sd, np.nan).astype(np.float32)
                    top = cov_set(Xc, c, vm, cand, K)
                    cm, cs = zstat(Xc[top], np.isfinite(Xc[top]) & ~gs[None, :])
                    Cz = np.clip((Xc[top] - cm) / cs, -10, 10).astype(np.float32)
                    U12.L = ctx                                   # c2_inputs pads covariates to the window length
                    c2 = c2_fill(pipe, [(z, Cz, sc)], g, K)[0] * sd + m
                    U12.L = L
                    c2 = np.clip(c2, lo - wd, hi + wd)
                    for meth, pr_ in (("linear", lin), ("ridge5", p5), ("chronos2_cov", c2)):
                        rowsA.append({"vessel": v, "window": int(w), "channel": int(c), "gap": g, "ctx": ctx, "th": th,
                                      "method": meth, "err": float(np.abs(pr_ - truth).mean() / sfull),
                                      "n_hidden": int(hid.sum() - 1)})
    print(v, "A done", len(rowsA), flush=True)
A = pd.DataFrame(rowsA)
out = R / ("r13" + ARGS.tag); out.mkdir(exist_ok=True)
if len(A):
    A.to_parquet(out / "companion_context.parquet", index=False)


def geo(df, a, b):
    m = df.groupby(["vessel", "method"]).err.mean().unstack()
    rr = m[a] / m[b]
    return float(np.exp(np.log(rr).mean())), int((rr < 1).sum()), len(rr)


if len(A):
  print("\nA. ratios (geometric mean over vessels), subsample of", A[["vessel", "window", "gap"]].drop_duplicates().shape[0], "series")
  for ctx in (512, 256):
    for th in (0.90, 0.95, 0.97):
        a = A[(A.ctx == ctx) & (A.th == th)]
        c_r = geo(a, "chronos2_cov", "ridge5"); c_l = geo(a, "chronos2_cov", "linear"); r_l = geo(a, "ridge5", "linear")
        print(f"ctx {ctx} th {th:.2f}: C2/ridge {c_r[0]:.3f} ({c_r[1]}/{c_r[2]}), C2/linear {c_l[0]:.3f}, ridge/linear {r_l[0]:.3f}, "
              f"mean hidden companions {a[a.method == 'linear'].n_hidden.mean():.1f}")

# ------------------------------------------------------------------ B. AR under realistic outages
if "B" not in ARGS.parts:
    sys.exit(0)
O13 = pd.read_parquet(R / "series" / "u13b.parquet")
keys = O13[O13.method == "linear"][["vessel", "window", "channel", "gap"]].drop_duplicates()


def ar_forecast(hist, g, p=5):
    y = hist[np.isfinite(hist)]
    if len(y) < 4 * p:
        return np.full(g, y[-1] if len(y) else 0.0)
    Y = y[p:]; Xm = np.column_stack([y[p - k - 1:len(y) - k - 1] for k in range(p)] + [np.ones(len(Y))])
    beta, *_ = np.linalg.lstsq(Xm, Y, rcond=None)
    buf = list(y[-p:]); out = []
    for _ in range(g):
        nxt = float(np.dot(beta[:p], buf[::-1][:p]) + beta[p]); out.append(nxt); buf.append(nxt)
    return np.array(out)


rowsB = []
rng = np.random.default_rng(13)
for v, kv in keys.groupby("vessel"):
    W = np.load(D / f"{v}.npy", mmap_mode="r")
    kv = kv.sample(min(400, len(kv)), random_state=13)
    for w, c, g in zip(kv.window, kv.channel, kv.gap):
        x = np.asarray(W[w, c], dtype=np.float64)
        s0 = L // 2 - g // 2; gap = np.zeros(L, bool); gap[s0:s0 + g] = True
        sfull = np.nanstd(x[np.isfinite(x)])
        if not (sfull > 1e-9) or not np.isfinite(x[s0 - 1]) or not np.isfinite(x[s0 + g]):
            continue
        truth = x[gap]
        lin = np.interp(np.arange(s0, s0 + g), [s0 - 1, s0 + g], [x[s0 - 1], x[s0 + g]])
        f = ar_forecast(x[max(0, s0 - 120):s0], g); b = ar_forecast(x[s0 + g:s0 + g + 120][::-1], g)[::-1]
        lam = 1.0 - (np.arange(g) + 0.5) / g
        ar = lam * f + (1 - lam) * b
        vis = np.isfinite(x) & ~gap; lo, hi = np.nanmin(x[vis]), np.nanmax(x[vis]); wd = hi - lo
        ar = np.clip(ar, lo - wd, hi + wd)
        for meth, pr_ in (("linear", lin), ("ar5", ar)):
            rowsB.append({"vessel": v, "window": int(w), "channel": int(c), "gap": int(g), "method": meth,
                          "err": float(np.abs(pr_ - truth).mean() / sfull)})
Bdf = pd.DataFrame(rowsB)
Bdf.to_parquet(out / "ar_outages.parquet", index=False)
ref = O13[O13.method.isin(["linear", "chronos2_uni", "kalman_ll"])].merge(Bdf[["vessel", "window", "channel", "gap"]].drop_duplicates())
print("\nB. outages, subsample", Bdf[Bdf.method == "linear"].shape[0], "series")
print("AR(5) / linear:", geo(Bdf, "ar5", "linear"))
print("same series from U13b: Chronos-2 uni / linear", geo(ref, "chronos2_uni", "linear"), " Kalman / linear", geo(ref, "kalman_ll", "linear"))
