"""R07 check: within-window ridge with K = 5 / 10 / 20 tags on the U10 draws (CPU, no deep models).
Reproduces the U10/U12 draw procedure exactly; K = 5 must match the stored ridge5 errors.

    python explore/ridge_k.py <u10 window dir> <out parquet>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

L = 512
d, outp = Path(sys.argv[1]), Path(sys.argv[2])
P = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))
DRAW = int(P["U10"]["draw_seed"]); R_TH = float(P["U8"]["companion_r"])
KS = [5, 10, 20]


def corr_rows(X, t, vis):                       # identical to impute_u8.corr_rows
    Y = X[:, vis]; y = Y[t]
    ok = np.isfinite(Y) & np.isfinite(y)[None, :]
    n = ok.sum(1)
    Ym = np.where(ok, Y, 0.0); ym = np.where(ok, y[None, :], 0.0)
    mx = Ym.sum(1) / np.maximum(n, 1); my = ym.sum(1) / np.maximum(n, 1)
    dx = np.where(ok, Y - mx[:, None], 0.0); dy = np.where(ok, y[None, :] - my[:, None], 0.0)
    r = (dx * dy).sum(1) / np.sqrt((dx ** 2).sum(1) * (dy ** 2).sum(1) + 1e-30)
    r[n < 32] = 0.0; r[t] = 0.0
    return np.abs(np.nan_to_num(r))


def reg_fill(X, t, gap, vis, cand, k, lam=1e-3):    # identical to impute_u8.reg_fill
    r = corr_rows(X, t, vis); r[~cand] = 0.0
    top = np.argsort(-r)[:k]; top = top[r[top] > 0]
    if len(top) == 0:
        return None
    A = X[top][:, vis].T; y = X[t, vis]
    ok = np.isfinite(A).all(1) & np.isfinite(y)
    if ok.sum() < 32:
        return None
    A, y = A[ok], y[ok]
    mu, sd = A.mean(0), A.std(0) + 1e-12
    Z = (A - mu) / sd
    beta = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(len(top)), Z.T @ (y - y.mean()))
    G = X[top][:, gap].T
    if not np.isfinite(G).all():
        return None
    return y.mean() + ((G - mu) / sd) @ beta


def linear(z, vis, gap):
    idx = np.arange(L); g = np.where(gap)[0]
    b = idx[vis & (idx < g.min())]; a = idx[vis & (idx > g.max())]
    if len(b) == 0:
        return np.full(len(g), z[a[0]])
    if len(a) == 0:
        return np.full(len(g), z[b[-1]])
    return z[b[-1]] + (z[a[0]] - z[b[-1]]) * (g - b[-1]) / (a[0] - b[-1])


man = json.loads((d / "manifest.json").read_text())["vessels"]
rows = []
for v in man:
    rng = np.random.default_rng(DRAW)
    W = np.load(d / f"{v}.npy"); O = np.isfinite(W)
    with np.errstate(all="ignore"):
        rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
    for g in (16, 32):
        s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
        pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
        pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
        usable = rule & O[:, :, gap1 | pl | pr].all(2)
        wi0 = np.where(usable.any(1))[0]
        cj0 = np.array([rng.choice(np.where(usable[i])[0]) for i in wi0], dtype=int)
        for scen in ("single", "hard"):
            for w, c in zip(wi0, cj0):
                x = W[w, c]; os_ = O[w, c]; vis = os_ & ~gap1
                with np.errstate(all="ignore"):
                    mz = np.nanmedian(np.where(vis, x, np.nan)); sv = np.nanstd(np.where(vis, x, np.nan))
                    sfull = np.nanstd(np.where(os_, x, np.nan))
                if not (np.isfinite(sv) and sv > 1e-9 and sfull > 1e-9):
                    continue
                z = np.where(os_, (x - mz) / sv, 0.0)
                lin = linear(z, vis, gap1)
                r = corr_rows(W[w], c, vis)
                hid = np.zeros(W.shape[1], bool); hid[c] = True
                if scen == "hard":
                    hid |= r >= R_TH
                cand = ~hid & O[w][:, gap1].all(1)
                zv = z[vis]; lo_, hi_ = zv.min(), zv.max(); wd = hi_ - lo_
                rel = sfull / sv
                rec = {"vessel": v, "scenario": scen, "gap": g, "window": int(w), "channel": int(c)}
                rows.append({**rec, "method": "linear", "err": np.abs(lin - z[gap1]).mean() / rel})
                for k in KS:
                    p = reg_fill(W[w], c, gap1, vis, cand, k)
                    pz = lin if p is None else np.clip((p - mz) / sv, lo_ - wd, hi_ + wd)
                    rows.append({**rec, "method": f"ridge{k}", "err": np.abs(pz - z[gap1]).mean() / rel})
    print(v, len(rows), flush=True)
pd.DataFrame(rows).to_parquet(outp, index=False)
