"""U9: in-window self-validated method selection (SVS) on fresh Alpha windows.

For every target series the candidate imputers are first run on two PSEUDO-gaps of the same length
placed in the visible part of the same window (left: ends 16 min before the real gap; right: starts
16 min after it), with the real gap also hidden. The method with the smallest pseudo-gap error is
then used for the real gap (svs); svs_noSSL selects among the training-free candidates only;
svs_w averages all candidates with weights 1/err^2. Truth of the real gap is never used.
Candidates: linear, ridge5 (training-free, within-window), saits_fleet (other vessels, label-free),
moment_dapt (Beta DAPT, label-free). Scenarios: single and hard (as U8). Range guard on all but linear.

    python -m explore.impute_u9 --data <fresh Alpha dir> --train_dir <alpha_u2f dir>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import finish, protocol, run_dir, write_json
from .impute import L, load_recon, moment_fill, simple_fill
from .impute_bench4 import CROP, fit, inst_norm, predict, robust_scaler
from .impute_u3 import crops, norm_train, to_union
from .impute_u8 import corr_rows, reg_fill

CHUNK = 400
CANDS = ["linear", "ridge5", "saits_fleet", "moment_dapt"]


def run_all(W, O, Wu, wi, cj, ti, hidden, z, os_, mz, sv, score, block, keep, scale, fleet, dapt, lo):
    """Predict the target series over `score` (n, L) with `block` (n, L) also hidden for the target;
    tags in `hidden` (n, C) are hidden over score|block. Returns {method: (n, L) z-space}."""
    n_ = len(wi)
    vis_t = os_ & ~score & ~block
    lin = simple_fill(z, vis_t | score, score, "linear")
    out = {"linear": lin, "moment_dapt": moment_fill(dapt, np.where(vis_t, z, 0.0).astype(np.float32), vis_t | score, score),
           "ridge5": lin.copy()}
    for i in range(n_):
        X = W[wi[i]]; seg = score[i]; vm = vis_t[i]
        cand = ~hidden[i] & O[wi[i]][:, seg].all(1); cand[cj[i]] = False
        p, _ = reg_fill(X, cj[i], seg, vm, cand, 5)          # hidden tags are never predictors
        if p is not None:
            out["ridge5"][i, seg] = (p - mz[i, 0]) / sv[i, 0]
    out["saits_fleet"] = np.zeros_like(z)
    uj = ti[cj]; hidmin = score | block
    for b in range(0, n_, CHUNK):
        sl = slice(b, b + CHUNK); m_ = len(wi[sl])
        Craw = Wu[wi[sl]][:, :, lo:lo + CROP].copy()
        hide = np.zeros(Craw.shape, bool)
        for r_ in range(m_):
            hide[r_, ti[hidden[b + r_]]] = hidmin[b + r_, lo:lo + CROP]
        Craw[:, ~keep, :] = np.nan
        vis_c = np.isfinite(Craw) & ~hide
        Xb, cc, ss = inst_norm(Craw, vis_c, scale)
        Xb[~vis_c] = np.nan
        ri = np.arange(m_); u_ = uj[sl]
        imp = predict(fleet, Xb.transpose(0, 2, 1)).transpose(0, 2, 1)
        nat = imp[ri, u_] * ss[ri, u_] + cc[ri, u_]
        pz = np.zeros((m_, L), np.float32); pz[:, lo:lo + CROP] = (nat - mz[sl]) / sv[sl]
        fb = ~keep[u_]; pz[fb] = lin[sl][fb]
        out["saits_fleet"][sl] = pz
    with np.errstate(all="ignore"):
        vz = np.where(vis_t, z, np.nan)
        lo_, hi_ = np.nanmin(vz, 1, keepdims=True), np.nanmax(vz, 1, keepdims=True)
    w_ = hi_ - lo_
    for k in ("moment_dapt", "ridge5", "saits_fleet"):
        out[k] = np.where(score, np.clip(out[k], lo_ - w_, hi_ + w_), 0.0).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--block", default="U9", help="U10 = raw-export fresh data (fleet-restricted LOVO)")
    ap.add_argument("--variant", default="mean", help="U10/M8: mean | snap evaluation windows")
    ap.add_argument("--seed", type=int, default=None, help="R08: override the model seed (seed repeats)")
    ap.add_argument("--tag", default="", help="R08: suffix of the output directory")
    a = ap.parse_args()
    t0 = time.time()
    P = protocol(); B = P[a.block]
    u10 = a.block == "U10"
    seed = int(B["model_seed"]) if u10 else int(P["U3"]["seed"])
    if a.seed is not None:
        seed = a.seed
    per_src = int(B["train_windows_per_vessel"]) if u10 else int(P["U3"]["source_windows_per_vessel"])
    R_TH = float(P["U8"]["companion_r"]); GAPS9 = [int(g) for g in P["U9"]["gaps"]]
    out = run_dir((f"u10__svs_{a.variant}" if u10 else "u9__svs") + a.tag); out.mkdir(parents=True, exist_ok=True)
    d, td = Path(a.data), Path(a.train_dir)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    vessels = [v for v, i in man["vessels"].items() if i["channels"] and (d / f"{v}.npy").exists()]
    has_tr = [v for v in vessels if (td / f"{v}_train.npy").exists()]
    tags = sorted({n for v in vessels for n in man["vessels"][v]["channels"]})
    src = {v: to_union(crops(np.load(td / f"{v}_train.npy"), per_src, seed), man["vessels"][v]["channels"], tags)
           for v in has_tr}
    dapt = load_recon("tsfm__dapt")
    lo = L // 2 - CROP // 2
    rows = []
    for v in vessels:
        names = man["vessels"][v]["channels"]
        fl = man["vessels"][v].get("fleet")                       # U10: sources from the same fleet only
        pool = np.concatenate([src[s] for s in has_tr if s != v and man["vessels"][s].get("fleet") == fl])
        med, scale, keep = robust_scaler(pool)
        fleet = fit("saits", norm_train(pool, scale, keep), seed)
        ti = np.array([tags.index(n) for n in names])
        print(f"[u9] {v} fleet model ready ({time.time() - t0:.0f}s)", flush=True)
        rng = np.random.default_rng(int(B["draw_seed"]))
        W = np.load(d / (f"{v}_snap.npy" if a.variant == "snap" else f"{v}.npy"))
        O = np.isfinite(W); Wu = to_union(W, names, tags)
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        for g in GAPS9:
            s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
            pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
            pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
            usable = rule & O[:, :, gap1 | pl | pr].all(2)
            wi0 = np.where(usable.any(1))[0]
            cj0 = np.array([rng.choice(np.where(usable[i])[0]) for i in wi0], dtype=int)
            for scen in ("single", "hard"):
                wi, cj = wi0, cj0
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
                hidden = np.zeros((n_, len(names)), bool); best_r = np.zeros(n_)
                for i in range(n_):
                    r = corr_rows(W[wi[i]], cj[i], O[wi[i], cj[i]] & ~gap1)
                    hidden[i, cj[i]] = True
                    if scen == "hard":
                        hidden[i] |= r >= R_TH
                    rr = r.copy(); rr[hidden[i]] = 0.0; best_r[i] = rr.max()
                args = (W, O, Wu, wi, cj, ti, hidden, z, os_, mz, sv)
                none = np.zeros_like(gs)
                real = run_all(*args, gs, none, keep, scale, fleet, dapt, lo)
                pe = {}
                for pg in (pl, pr):
                    ps = np.tile(pg, (n_, 1))
                    pp = run_all(*args, ps, gs, keep, scale, fleet, dapt, lo)
                    for k in CANDS:
                        pe.setdefault(k, []).append(np.abs(pp[k][:, pg] - z[:, pg]).mean(1))
                perr = np.stack([np.mean(pe[k], 0) for k in CANDS], 1)          # (n, cands)
                pick = perr.argmin(1)
                stack = np.stack([real[k] for k in CANDS], 1)                    # (n, cands, L)
                preds = dict(real)
                preds["svs"] = stack[np.arange(n_), pick]
                nossl = perr[:, :2].argmin(1)
                preds["svs_noSSL"] = stack[np.arange(n_), nossl]
                w = 1.0 / (perr + 1e-3) ** 2; w = w / w.sum(1, keepdims=True)
                preds["svs_w"] = (stack * w[:, :, None]).sum(1)
                rel = sfull / sv[:, 0]
                for meth, prd in preds.items():
                    mae_z = np.abs(prd[:, gap1] - z[:, gap1]).mean(1)
                    rows.append(pd.DataFrame({"vessel": v, "scenario": scen, "gap": g, "method": meth,
                                              "channel": cj, "window": wi, "tag": np.array(names)[cj],
                                              "err": mae_z / rel, "err_vis": mae_z, "mae_native": mae_z * sv[:, 0],
                                              "best_r_vis": best_r, "pick": np.array(CANDS)[pick]}))
                cur = pd.concat(rows[-len(preds):])
                print(f"[u9] {v} {scen} gap {g}: {n_} series ({time.time() - t0:.0f}s)",
                      cur.groupby("method").err.mean().round(3).to_dict(), flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    finish(out, "ok", [out / "series_errors.parquet"], t0=t0)


if __name__ == "__main__":
    main()
