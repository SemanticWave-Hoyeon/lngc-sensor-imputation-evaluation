"""U8: redundancy-controlled evaluation with training-free regression baselines.

Scenarios (gaps 16 / 32 min):
  single   the U3/U5 single-channel draws (target tag hidden only) - for reference
  hard     same draws; the target AND every tag whose |r| with the target on the VISIBLE minutes of
           the window is >= R_TH ("companions") are hidden over the gap
  keyhard  every usable tag of a key quantity group (extended name rules, KEY_GROUPS_U8); the whole
           group AND the companions of the scored tag are hidden
Methods: linear, corr1 (OLS on the most correlated still-visible tag, fitted on the visible minutes of
the same window), ridge5 (ridge on the 5 most correlated still-visible tags, same fit), moment_dapt,
saits_fleet (other vessels only) and saits_indomain (target training windows). The U3b range guard
is applied to EVERY method except linear (R06 M4: symmetric).
Errors: err (MAE / whole-window std, as before), err_vis (MAE / visible std, truth-free scale),
mae_native.

    python -m explore.impute_u8 --data <window dir> [--train_dir <dir>] --block U8S|U8K
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import finish, protocol, run_dir, write_json
from .impute import L, load_recon, moment_fill, simple_fill
from .impute_bench4 import CROP, fit, inst_norm, predict, robust_scaler
from .impute_u3 import crops, norm_train, to_union

GAPS8 = [16, 32]
CHUNK = 400
KEY_GROUPS_U8 = {   # duplicate / derived tags of the same quantity are in the same group; extend the patterns
    # for exports whose tag names do not follow the ISO 19848 path style
    "ME fuel": r"MainEngine\d/Fuel(Gas|Oil)/Flow/MassFlow|MainEngine/Fuel.*/Total/MassFlowDay",
    "GE fuel": r"GeneratorEngine/Fuel(Gas|Oil)/Ge\d",
    "shaft power": r"Shaft/(Power|Torque)",
    "ME power": r"MainEngine\d?/(Power|Load)|MainEngine/Total/Load",
    "ship speed": r"GPS1/(Sog|Lostw)",
    "DG power": r"DieselGenerator\d/Power",
}


def corr_rows(X, t, vis):
    """|r| of every channel of X (C, L) with channel t over the minutes `vis` (NaN-aware)."""
    Y = X[:, vis]; y = Y[t]
    ok = np.isfinite(Y) & np.isfinite(y)[None, :]
    n = ok.sum(1)
    Ym = np.where(ok, Y, 0.0); ym = np.where(ok, y[None, :], 0.0)
    mx = Ym.sum(1) / np.maximum(n, 1); my = ym.sum(1) / np.maximum(n, 1)
    dx = np.where(ok, Y - mx[:, None], 0.0); dy = np.where(ok, y[None, :] - my[:, None], 0.0)
    r = (dx * dy).sum(1) / np.sqrt((dx ** 2).sum(1) * (dy ** 2).sum(1) + 1e-30)
    r[n < 32] = 0.0; r[t] = 0.0
    return np.abs(np.nan_to_num(r))


def reg_fill(X, t, gap, vis, cand, k, lam=1e-3):
    """Predict channel t over `gap` from the k candidates with largest |r| (fitted on `vis`)."""
    r = corr_rows(X, t, vis); r[~cand] = 0.0
    top = np.argsort(-r)[:k]; top = top[r[top] > 0]
    if len(top) == 0:
        return None, 0.0
    A = X[top][:, vis].T; y = X[t, vis]
    ok = np.isfinite(A).all(1) & np.isfinite(y)
    if ok.sum() < 32:
        return None, float(r[top[0]])
    A, y = A[ok], y[ok]
    mu, sd = A.mean(0), A.std(0) + 1e-12
    Z = (A - mu) / sd
    beta = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(len(top)), Z.T @ (y - y.mean()))
    G = X[top][:, gap].T
    if not np.isfinite(G).all():
        return None, float(r[top[0]])
    return y.mean() + ((G - mu) / sd) @ beta, float(r[top[0]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--train_dir", default=None)
    ap.add_argument("--block", required=True, help="U8S = Gamma U5 windows, U8K = Alpha U2H windows")
    a = ap.parse_args()
    t0 = time.time()
    P = protocol(); B = P["U8"]
    gamma = a.block == "U8S"
    draw_seed = int(P["U5"]["seed"] if gamma else P["U2H"]["seed"])     # identical single draws to U5 / U3
    seed = int(P["U4"]["seed"] if gamma else P["U3"]["seed"])
    per_src = int(P["U4"]["train_windows_per_vessel"] if gamma else P["U3"]["source_windows_per_vessel"])
    R_TH = float(B["companion_r"])
    out = run_dir("u8__gamma" if gamma else "u8__alpha"); out.mkdir(parents=True, exist_ok=True)
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    td = Path(a.train_dir) if a.train_dir else d
    vessels = [v for v, i in man["vessels"].items() if i["channels"]]
    has_tr = [v for v in vessels if (td / f"{v}_train.npy").exists()]
    tags = sorted({n for v in vessels for n in man["vessels"][v]["channels"]})
    src = {v: to_union(crops(np.load(td / f"{v}_train.npy"), per_src, seed), man["vessels"][v]["channels"], tags)
           for v in has_tr}
    dapt = load_recon("tsfm__dapt")
    lo = L // 2 - CROP // 2
    rows, info = [], {}
    for v in vessels:
        names = man["vessels"][v]["channels"]; names_a = np.array(names)
        pool = np.concatenate([src[s] for s in has_tr if s != v])
        med, scale, keep = robust_scaler(pool)
        models = {"saits_fleet": fit("saits", norm_train(pool, scale, keep), seed)}
        if v in has_tr:
            models["saits_indomain"] = fit("saits", norm_train(src[v], scale, keep), seed)
        ti = np.array([tags.index(n) for n in names])
        grp = np.full(len(names), -1)
        for gi, pat in enumerate(KEY_GROUPS_U8.values()):
            for c, n in enumerate(names):
                if grp[c] < 0 and re.search(pat, n):
                    grp[c] = gi
        info[v] = {"key_tags": {k: names_a[grp == gi].tolist() for gi, k in enumerate(KEY_GROUPS_U8)}}
        print(f"[u8] {v} models ready ({time.time() - t0:.0f}s)", flush=True)
        rng = np.random.default_rng(draw_seed)
        W = np.load(d / f"{v}.npy"); O = np.isfinite(W)
        Wu = to_union(W, names, tags)
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        for g in [16, 32, 64, 128]:                     # same rng consumption as U3/U5 (draw order)
            s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
            usable = rule & O[:, :, gap1].all(2)
            wi_s = np.where(usable.any(1))[0]
            cj_s = np.array([rng.choice(np.where(usable[i])[0]) for i in wi_s], dtype=int)
            if g not in GAPS8:
                continue
            wk, ck = np.where(usable & (grp >= 0)[None, :])
            for scen, wi, cj in (("single", wi_s, cj_s), ("hard", wi_s, cj_s), ("keyhard", wk, ck)):
                xs, os_ = W[wi, cj], O[wi, cj]
                gs = np.tile(gap1, (len(wi), 1)); vis = os_ & ~gs
                with np.errstate(all="ignore"):
                    mz = np.nanmedian(np.where(vis, xs, np.nan), 1, keepdims=True)
                    sv = np.nanstd(np.where(vis, xs, np.nan), 1, keepdims=True)
                    sfull = np.nanstd(np.where(os_, xs, np.nan), 1)
                ok = np.isfinite(sv[:, 0]) & (sv[:, 0] > 1e-9) & (sfull > 1e-9)
                wi, cj, xs, os_, gs, mz, sv, sfull = wi[ok], cj[ok], xs[ok], os_[ok], gs[ok], mz[ok], sv[ok], sfull[ok]
                n_ = len(wi)
                z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)
                lin = simple_fill(z, os_, gs, "linear")
                preds = {"linear": lin, "moment_dapt": moment_fill(dapt, z, os_, gs),
                         "corr1": lin.copy(), "ridge5": lin.copy()}
                hidden = np.zeros((n_, len(names)), bool)                 # vessel-layout tags hidden over the gap
                best_r_all = np.zeros(n_); best_r_vis = np.zeros(n_); n_comp = np.zeros(n_, int)
                for i in range(n_):
                    X = W[wi[i]]; vm = O[wi[i], cj[i]] & ~gap1
                    r = corr_rows(X, cj[i], vm)
                    best_r_all[i] = r.max()
                    h = np.zeros(len(names), bool); h[cj[i]] = True
                    if scen in ("hard", "keyhard"):
                        h |= r >= R_TH
                    if scen == "keyhard":
                        h |= grp == grp[cj[i]]
                    hidden[i] = h; n_comp[i] = int(h.sum()) - 1
                    cand = ~h & O[wi[i]][:, gap1].all(1)
                    rr = r.copy(); rr[~cand] = 0.0; best_r_vis[i] = rr.max()
                    for name, k in (("corr1", 1), ("ridge5", 5)):
                        p, _ = reg_fill(X, cj[i], gap1, vm, cand, k)
                        if p is not None:
                            preds[name][i, gap1] = (p - mz[i, 0]) / sv[i, 0]
                with np.errstate(all="ignore"):
                    vz = np.where(os_ & ~gs, z, np.nan)
                    lo_, hi_ = np.nanmin(vz, 1, keepdims=True), np.nanmax(vz, 1, keepdims=True)
                w_ = hi_ - lo_
                uj = ti[cj]; gcrop = gap1[lo:lo + CROP]
                for k in models:
                    preds[k] = np.zeros_like(z)
                for b in range(0, n_, CHUNK):
                    sl = slice(b, b + CHUNK); m_ = len(wi[sl])
                    Craw = Wu[wi[sl]][:, :, lo:lo + CROP].copy()
                    hide = np.zeros(Craw.shape, bool)
                    for r_ in range(m_):
                        hide[r_, ti[hidden[b + r_]]] = gcrop
                    Craw[:, ~keep, :] = np.nan
                    vis_c = np.isfinite(Craw) & ~hide
                    Xb, cc, ss = inst_norm(Craw, vis_c, scale)
                    Xb[~vis_c] = np.nan
                    ri = np.arange(m_); u_ = uj[sl]
                    for k, mdl in models.items():
                        imp = predict(mdl, Xb.transpose(0, 2, 1)).transpose(0, 2, 1)
                        nat = imp[ri, u_] * ss[ri, u_] + cc[ri, u_]
                        pz = np.zeros((m_, L), np.float32); pz[:, lo:lo + CROP] = (nat - mz[sl]) / sv[sl]
                        fb = ~keep[u_]; pz[fb] = lin[sl][fb]
                        preds[k][sl] = np.where(gs[sl], np.clip(pz, lo_[sl] - w_[sl], hi_[sl] + w_[sl]), 0.0)
                for k in ("moment_dapt", "corr1", "ridge5"):               # same range guard for every method
                    preds[k] = np.where(gs, np.clip(preds[k], lo_ - w_, hi_ + w_), 0.0).astype(np.float32)
                rel = sfull / sv[:, 0]
                gname = np.where(grp[cj] >= 0, np.array(list(KEY_GROUPS_U8) + [""])[grp[cj]], "")
                for meth, pr in preds.items():
                    mae_z = np.abs(pr[:, gap1] - z[:, gap1]).mean(1)
                    rows.append(pd.DataFrame({"vessel": v, "scenario": scen, "gap": g, "method": meth,
                                              "channel": cj, "window": wi, "tag": names_a[cj], "group": gname,
                                              "err": mae_z / rel, "err_vis": mae_z, "mae_native": mae_z * sv[:, 0],
                                              "best_r_all": best_r_all, "best_r_vis": best_r_vis,
                                              "n_hidden_extra": n_comp, "fallback": ~keep[uj]}))
                cur = pd.concat(rows[-len(preds):])
                print(f"[u8] {v} {scen} gap {g}: {n_} series ({time.time() - t0:.0f}s)",
                      cur.groupby("method").err.mean().round(3).to_dict(), flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    write_json(out / "info.json", info)
    finish(out, "ok", [out / "series_errors.parquet", out / "info.json"], t0=t0)


if __name__ == "__main__":
    main()
