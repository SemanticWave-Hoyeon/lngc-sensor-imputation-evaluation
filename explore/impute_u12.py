"""U12: due-diligence check of stronger foundation models on the U10 data (protocol addendum U12).

  chronos2_uni     Chronos-2 zero-shot, target only
  chronos2_cov     Chronos-2 zero-shot, target + the K most correlated still-visible tags as covariates
                   known over the gap (past and future values)
  chronos2_ft_cov  same, after LoRA fine-tuning on the other same-fleet vessels' training windows
  moment_small     MOMENT-1-small DAPT (as U2-U11); moment_large_zs / moment_large_dapt MOMENT-1-large
  linear, ridge5   reference (ridge5 = U8 within-window ridge on the 5 best still-visible tags)
Chronos-2 forecasts the gap forward from the left context and backward from the right context
(time-reversed); the two are blended linearly across the gap. Every non-linear method gets the U3b
range guard. Same draws and scenarios (single, hard) as U10.

    python -m explore.impute_u12 --data <u10 dir>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import CHRONOS2
from .common import finish, protocol, run_dir
from .impute import DEV, L, load_recon, moment_fill, simple_fill
from .impute_u8 import corr_rows, reg_fill


def zstat(X, vis):
    with np.errstate(all="ignore"):
        m = np.nanmedian(np.where(vis, X, np.nan), -1, keepdims=True)
        s = np.nanstd(np.where(vis, X, np.nan), -1, keepdims=True)
    return np.nan_to_num(m), np.where(np.isfinite(s) & (s > 1e-9), s, 1.0)


def cov_set(X, t, vm, cand, k):
    r = corr_rows(X, t, vm); r[~cand] = 0.0
    top = np.argsort(-r)[:k]
    return top[r[top] > 0]


def c2_inputs(z, C, s0, g, k, reverse):
    """z (L,) target in z units; C (k', L) covariates in z units; returns one dict (schema: k covariates)."""
    names = [f"c{i}" for i in range(k)]
    Cp = np.full((k, L), np.nan, np.float32); Cp[:len(C)] = C
    if not reverse:
        tgt, past, fut = z[:s0], Cp[:, :s0], Cp[:, s0:s0 + g]
    else:
        tgt, past, fut = z[s0 + g:][::-1], Cp[:, s0 + g:][:, ::-1], Cp[:, s0:s0 + g][:, ::-1]
    d = {"target": np.ascontiguousarray(tgt, np.float32)}
    if k:
        d["past_covariates"] = {n: np.ascontiguousarray(past[i]) for i, n in enumerate(names)}
        d["future_covariates"] = {n: np.ascontiguousarray(fut[i]) for i, n in enumerate(names)}
    return d


def c2_fill(pipe, items, g, k):
    """items: list of (z (L,), C (k', L), s0). Returns (n, g) blended forward/backward forecasts."""
    out = np.zeros((len(items), g), np.float32)
    w = 1.0 - (np.arange(g) + 0.5) / g
    for b in range(0, len(items), 256):
        chunk = items[b:b + 256]
        fw = [c2_inputs(z, C, s0, g, k, False) for z, C, s0 in chunk]
        bw = [c2_inputs(z, C, s0, g, k, True) for z, C, s0 in chunk]
        _, mf = pipe.predict_quantiles(fw, prediction_length=g, quantile_levels=[0.5])
        _, mb = pipe.predict_quantiles(bw, prediction_length=g, quantile_levels=[0.5])
        for i in range(len(chunk)):
            f = mf[i].float().cpu().numpy().reshape(-1)[:g]; r = mb[i].float().cpu().numpy().reshape(-1)[:g][::-1]
            out[b + i] = w * f + (1 - w) * r
    return out


def ft_items(Tr, rng, n, k, R):
    """Fine-tuning dicts from training windows: random channel, K best-correlated covariates (known future)."""
    items = []
    for _ in range(n):
        X = Tr[rng.integers(len(Tr))]
        ok = np.where((np.isfinite(X).mean(1) >= 0.95) & (np.nanstd(X, 1) > 1e-9))[0]
        if len(ok) < 2:
            continue
        t = int(rng.choice(ok)); vis = np.isfinite(X[t])
        top = cov_set(X, t, vis, np.isfinite(X).mean(1) >= 0.95, k)
        m, s = zstat(X, np.isfinite(X))
        Z = np.clip((X - m) / s, -R, R).astype(np.float32)
        rev = rng.random() < 0.5                       # half the samples time-reversed (backward pass at inference)
        tg = Z[t][::-1] if rev else Z[t]
        Cz = Z[top][:, ::-1] if rev else Z[top]
        Cp = np.full((k, L), np.nan, np.float32); Cp[:len(Cz)] = Cz
        items.append({"target": np.ascontiguousarray(tg),
                      "past_covariates": {f"c{i}": np.ascontiguousarray(Cp[i]) for i in range(k)},
                      "future_covariates": {f"c{i}": None for i in range(k)}})
    return items


def load_large(ckpt):
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-large", model_kwargs={"task_name": "reconstruction"})
    m.init()
    if ckpt:
        st = torch.load(run_dir(ckpt) / "model.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(st["model"], strict=False)
    return m.to(DEV).eval()


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--block", default="U10", help="U13: U9 = Alpha fresh windows (draw seed of U9)")
    ap.add_argument("--light", action="store_true", help="U13: zero-shot Chronos-2 + references only")
    ap.add_argument("--ft_only", action="store_true", help="R08: LoRA seed repeat; no MOMENT-large models")
    ap.add_argument("--seed", type=int, default=None, help="R08: override the U12 seed (series draw and trainer)")
    ap.add_argument("--tag", default="", help="R08: suffix of the output directory")
    a = ap.parse_args()
    t0 = time.time()
    from chronos import Chronos2Pipeline
    P = protocol(); B = P[a.block]; C12 = P["U12"]
    if a.seed is not None:
        C12 = dict(C12, seed=a.seed)
    K = int(C12["n_covariates"]); R_TH = float(P["U8"]["companion_r"])
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    vessels = list(man["vessels"])
    if a.smoke:                                            # pipeline check: one vessel, tiny fine-tune, few windows
        C12 = dict(C12, ft_steps=10, ft_series_per_source=40)
    base = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda")
    msmall = load_recon("tsfm__dapt")
    mlz = None if a.light or a.ft_only else load_large(None)
    mld = load_large("tsfm__dapt_large") if not (a.light or a.ft_only) and (run_dir("tsfm__dapt_large") / "model.pt").exists() else None
    name = "u12__fm_smoke" if a.smoke else {"U9": "u13__alpha", "U7": "u15__fuelcast"}.get(a.block, "u12__fm") + a.tag
    out = run_dir(name); out.mkdir(parents=True, exist_ok=True)
    rows, info = [], {"moment_large_dapt": mld is not None}
    for v in (vessels[-1:] if a.smoke else vessels):
        fl = man["vessels"][v].get("fleet")
        if not man["vessels"][v]["channels"] or not (d / f"{v}.npy").exists():
            continue
        srcs = [s for s in vessels if s != v and man["vessels"][s].get("fleet") == fl]
        rng = np.random.default_rng([int(C12["seed"]), sum(map(ord, v))])
        items = []
        for s in ([] if a.light else srcs):
            items += ft_items(np.load(d / f"{s}_train.npy", mmap_mode="r"), rng, int(C12["ft_series_per_source"]), K, 10.0)
        ft = None if a.light else base.fit(items, prediction_length=int(C12["ft_prediction_length"]), finetune_mode="lora",
                      learning_rate=float(C12["ft_lr"]), num_steps=int(C12["ft_steps"]), batch_size=int(C12["ft_batch"]),
                      output_dir=str(out / f"ft_{v}"), remove_printer_callback=True,
                      **({"seed": int(C12["seed"])} if a.seed is not None else {}))
        print(f"[u12] {v} fine-tuned on {len(items)} series from {srcs} ({time.time() - t0:.0f}s)", flush=True)
        names = man["vessels"][v]["channels"]
        drng = np.random.default_rng(int(B.get("draw_seed", B.get("seed"))))
        W = np.load(d / f"{v}.npy"); O = np.isfinite(W)
        if a.smoke:
            W, O = W[:12], O[:12]
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        for g in (16, 32):                                    # U10 draw procedure
            s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
            pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
            pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
            usable = rule & O[:, :, gap1 | pl | pr].all(2)
            wi0 = np.where(usable.any(1))[0]
            cj0 = np.array([drng.choice(np.where(usable[i])[0]) for i in wi0], dtype=int)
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
                vis = os_ & ~gs                                  # recompute after filtering rows
                n = len(wi)
                z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)
                lin = simple_fill(z, os_, gs, "linear")
                preds = {"linear": lin, "ridge5": lin.copy()}
                zin = np.where(vis, z, 0.0).astype(np.float32)
                preds["moment_small"] = moment_fill(msmall, zin, os_, gs)
                if mlz is not None:
                    preds["moment_large_zs"] = moment_fill(mlz, zin, os_, gs)
                if mld is not None:
                    preds["moment_large_dapt"] = moment_fill(mld, zin, os_, gs)
                it_cov, it_uni = [], []
                for i in range(n):
                    X = W[wi[i]]; vm = O[wi[i], cj[i]] & ~gap1
                    r = corr_rows(X, cj[i], vm)
                    hid = np.zeros(len(names), bool); hid[cj[i]] = True
                    if scen == "hard":
                        hid |= r >= R_TH
                    cand = ~hid & O[wi[i]][:, gap1].all(1)
                    p, _ = reg_fill(X, cj[i], gap1, vm, cand, 5)
                    if p is not None:
                        preds["ridge5"][i, gap1] = (p - mz[i, 0]) / sv[i, 0]
                    top = cov_set(X, cj[i], vm, cand, K)
                    cm, cs = zstat(X[top], np.isfinite(X[top]) & ~gap1[None, :])
                    Cz = np.clip((X[top] - cm) / cs, -10, 10).astype(np.float32)
                    zt = np.where(vis[i], z[i], np.nan).astype(np.float32)
                    it_cov.append((zt, Cz, s0)); it_uni.append((zt, np.zeros((0, L), np.float32), s0))
                for name, pipe, its, k in (("chronos2_uni", base, it_uni, 0), ("chronos2_cov", base, it_cov, K),
                                           ("chronos2_ft_cov", ft, it_cov, K)):
                    if pipe is None:
                        continue
                    pz = np.zeros_like(z); pz[:, gap1] = c2_fill(pipe, its, g, k); preds[name] = pz
                with np.errstate(all="ignore"):
                    vz = np.where(vis, z, np.nan)
                    lo_, hi_ = np.nanmin(vz, 1, keepdims=True), np.nanmax(vz, 1, keepdims=True)
                w_ = hi_ - lo_
                for k in preds:
                    if k != "linear":
                        preds[k] = np.where(gs, np.clip(preds[k], lo_ - w_, hi_ + w_), 0.0).astype(np.float32)
                rel = sfull / sv[:, 0]
                for k, p in preds.items():
                    mae = np.abs(p[:, gap1] - z[:, gap1]).mean(1)
                    rows.append(pd.DataFrame({"vessel": v, "fleet": fl, "scenario": scen, "gap": g, "method": k,
                                              "window": wi, "channel": cj, "err": mae / rel, "err_vis": mae}))
                cur = pd.concat(rows[-len(preds):])
                print(f"[u12] {v} {scen} gap {g}: {n}", cur.groupby("method").err.mean().round(3).to_dict(), flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    (out / "info.json").write_text(json.dumps(info))
    finish(out, "ok", [out / "series_errors.parquet"], t0=t0)


if __name__ == "__main__":
    main()
