"""U2H-fix2: SAITS/BRITS with per-crop, per-channel instance normalisation (the RevIN-style
normalisation MOMENT gets), on 256-min crops. Global median/IQR only sets a floor for the
instance scale. Same (window, channel) draws as impute_bench.py / impute_bench2.py.

    python -m explore.impute_bench4 --data <alpha_u2f dir>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import finish, protocol, run_dir, write_json
from .impute import L, simple_fill

GAPS = [16, 32, 64, 128]
CROP = 256
PAUSE = float(os.environ.get("TSFM_PAUSE_MS", "0")) / 1000.0


def pchip_fill(x, obs, gap):
    from scipy.interpolate import PchipInterpolator
    out = np.zeros_like(x, dtype=np.float32); t = np.arange(x.shape[1])
    for i in range(len(x)):
        vis = obs[i] & ~gap[i]
        if vis.sum() < 2:
            continue
        out[i, gap[i]] = PchipInterpolator(t[vis], x[i, vis], extrapolate=True)(t[gap[i]])
    return out


def ll_kalman_fill(x, obs, gap):
    """Local-level (random walk + noise) RTS smoother, vectorised over series."""
    N, T = x.shape
    vis = obs & ~gap
    d1 = np.diff(np.where(vis, x, np.nan), axis=1)
    with np.errstate(all="ignore"):
        q = np.nan_to_num(np.nanvar(d1, 1)) + 1e-10
    r = 0.1 * q
    m = np.zeros((N, T)); P = np.zeros((N, T)); mp = np.zeros((N, T)); Pp = np.zeros((N, T))
    first = np.argmax(vis, 1)
    mc = x[np.arange(N), first].astype(float); Pc = q * 100
    for t in range(T):
        if t > 0:
            Pc = Pc + q
        mp[:, t], Pp[:, t] = mc, Pc
        o = vis[:, t]
        K = Pc / (Pc + r)
        mc = np.where(o, mc + K * (np.nan_to_num(x[:, t]) - mc), mc)
        Pc = np.where(o, (1 - K) * Pc, Pc)
        m[:, t], P[:, t] = mc, Pc
    ms = m.copy()
    for t in range(T - 2, -1, -1):
        C = P[:, t] / Pp[:, t + 1]
        ms[:, t] = m[:, t] + C * (ms[:, t + 1] - mp[:, t + 1])
    return np.where(gap, ms, 0.0).astype(np.float32)


def robust_scaler(Tr):
    """Per-channel median / IQR from the training windows; channels constant there are dropped."""
    med = np.nanmedian(Tr, (0, 2))
    q75, q25 = np.nanpercentile(Tr, 75, (0, 2)), np.nanpercentile(Tr, 25, (0, 2))
    iqr = q75 - q25
    sd = np.nanstd(Tr, (0, 2))
    scale = np.where(iqr > 1e-6 * (np.abs(med) + 1), iqr, sd)
    keep = np.isfinite(med) & np.isfinite(scale) & (scale > 1e-6 * (np.abs(med) + 1))
    return med, np.where(keep, scale, 1.0), keep


def to_z(W, med, scale, keep):
    Z = (W - med[None, :, None]) / scale[None, :, None]
    Z = np.clip(Z, -10, 10)
    Z[:, ~keep, :] = np.nan
    return Z


FLOOR = float(os.environ.get("INST_FLOOR", "1e-6"))


def inst_norm(Z, vis, gscale):
    """Z (n, C, T) native. Centre/scale each (crop, channel) by its visible median / std, std floored
    at FLOOR x the global channel scale; clipped to +-10. Returns normalised Z, centre, scale."""
    with np.errstate(all="ignore"):
        Zv = np.where(vis, Z, np.nan)
        c = np.nanmedian(Zv, 2, keepdims=True); s = np.nanstd(Zv, 2, keepdims=True)
    c = np.nan_to_num(c); s = np.maximum(np.nan_to_num(s), FLOOR * gscale[None, :, None])
    return np.clip((Z - c) / s, -10, 10).astype(np.float32), c, s


def fit(kind, Ztr, seed):
    from pypots.imputation import BRITS, SAITS
    from pypots.optim import Adam
    rng = np.random.default_rng(seed)
    n = len(Ztr); k = max(1, n // 10); idx = rng.permutation(n)
    tr, va = Ztr[idx[k:]], Ztr[idx[:k]]
    va_in = va.copy(); hide = (rng.random(va.shape) < 0.1) & np.isfinite(va); va_in[hide] = np.nan
    common = dict(n_steps=Ztr.shape[1], n_features=Ztr.shape[2], epochs=40, patience=6, batch_size=32,
                  optimizer=Adam(lr=1e-3), device="cuda")
    if kind == "saits":
        m = SAITS(n_layers=2, d_model=128, n_heads=4, d_k=32, d_v=32, d_ffn=256, dropout=0.1, **common)
    else:
        m = BRITS(rnn_hidden_size=128, **common)
    m.fit({"X": tr}, {"X": va_in, "X_ori": va})
    return m


def predict(m, X, batch=64):
    out = []
    for b in range(0, len(X), batch):
        out.append(m.predict({"X": X[b:b + batch]})["imputation"])
        if PAUSE:
            time.sleep(PAUSE)
    return np.concatenate(out).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    t0 = time.time()
    H = protocol()["U2H"]
    out = run_dir("u2h__bench_fix3"); out.mkdir(parents=True, exist_ok=True)
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    rows, info = [], {}
    lo = L // 2 - CROP // 2
    for v, vinfo in man["vessels"].items():
        if not vinfo["channels"] or not (d / f"{v}_train.npy").exists():
            continue
        rng = np.random.default_rng(int(H["seed"]))
        W = np.load(d / f"{v}.npy"); Tr = np.load(d / f"{v}_train.npy")
        med, scale, keep = robust_scaler(Tr)
        # training crops: random 256-min crops of the training windows
        cr = np.random.default_rng(int(H["seed"]) + 1)
        starts = cr.integers(0, L - CROP + 1, len(Tr))
        Craw = np.stack([Tr[i, :, s:s + CROP] for i, s in enumerate(starts)])
        Craw[:, ~keep, :] = np.nan
        Ztr = inst_norm(Craw, np.isfinite(Craw), scale)[0]
        Ztr[~np.isfinite(Craw)] = np.nan
        Ztr = Ztr.transpose(0, 2, 1)
        models = {k: fit(k, Ztr, int(H["seed"])) for k in ("saits", "brits")}
        info[v] = {"channels": int(len(keep)), "kept_for_deep": int(keep.sum())}
        print(f"[u2h-fix3] {v} trained, deep channels {keep.sum()}/{len(keep)} ({time.time() - t0:.0f}s)", flush=True)
        O = np.isfinite(W)
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        lin_ref = {}
        for g in GAPS:
            s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
            usable = rule & O[:, :, gap1].all(2)
            for scen in ("single", "outage"):
                if scen == "single":
                    wi = np.where(usable.any(1))[0]
                    cj = np.array([rng.choice(np.where(usable[i])[0]) for i in wi], dtype=int)
                else:
                    wi, cj = np.where(usable)
                xs, os_ = W[wi, cj], O[wi, cj]
                gs = np.tile(gap1, (len(wi), 1))
                vis = os_ & ~gs
                with np.errstate(all="ignore"):
                    mz = np.nanmedian(np.where(vis, xs, np.nan), 1, keepdims=True)
                    sv = np.nanstd(np.where(vis, xs, np.nan), 1, keepdims=True)
                    sfull = np.nanstd(np.where(os_, xs, np.nan), 1)
                ok = np.isfinite(sv[:, 0]) & (sv[:, 0] > 1e-9) & (sfull > 1e-9)
                wi, cj, xs, os_, gs, mz, sv, sfull = wi[ok], cj[ok], xs[ok], os_[ok], gs[ok], mz[ok], sv[ok], sfull[ok]
                z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)
                lin = simple_fill(z, os_, gs, "linear")
                preds = {}
                # deep models on the 256-min crop centred on the gap
                uw = np.unique(wi)
                pos = {u: i for i, u in enumerate(uw)}
                gcrop = gap1[lo:lo + CROP]
                if scen == "outage":
                    Craw = W[uw][:, :, lo:lo + CROP].copy()
                    rows_idx = [pos[w] for w in wi]
                    hide = np.zeros(Craw.shape, bool); hide[:, :, gcrop] = True
                else:
                    Craw = W[uw][[pos[w] for w in wi]][:, :, lo:lo + CROP].copy()
                    rows_idx = list(range(len(wi)))
                    hide = np.zeros(Craw.shape, bool); hide[np.arange(len(wi)), cj] = gcrop
                Craw[:, ~keep, :] = np.nan
                vis_c = np.isfinite(Craw) & ~hide
                Xb, cc, ss = inst_norm(Craw, vis_c, scale)
                Xb[~vis_c] = np.nan
                for k, mdl in models.items():
                    imp = predict(mdl, Xb.transpose(0, 2, 1)).transpose(0, 2, 1)          # (., C, CROP)
                    ri = np.asarray(rows_idx)
                    nat = imp[ri, cj] * ss[ri, cj] + cc[ri, cj]
                    p = np.zeros_like(z)
                    p[:, lo:lo + CROP] = (nat - mz) / sv
                    p[~keep[cj]] = lin[~keep[cj]]
                    preds[k] = np.where(gs, p, 0.0).astype(np.float32)
                rel = sfull / sv[:, 0]
                lin_ref[scen] = np.round(np.median(np.abs(lin[:, gap1] - z[:, gap1]).mean(1) / rel), 3)
                for meth, pr in preds.items():
                    err = np.abs(pr[:, gap1] - z[:, gap1]).mean(1) / rel
                    rows.append(pd.DataFrame({"vessel": v, "scenario": scen, "gap": g, "method": meth,
                                              "channel": cj, "window": wi, "err": err, "rel": rel,
                                              "deep_fallback": ~keep[cj]}))
            cur = pd.concat(rows[-4:])
            sm = cur.groupby(["scenario", "method"]).err.median().round(3).to_dict()
            ln = {s_: np.median(np.abs(lin_ref[s_])) for s_ in lin_ref}
            print(f"[u2h-fix3] {v} gap {g} done ({time.time() - t0:.0f}s) median err {sm} linear {ln}", flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    write_json(out / "info.json", info)
    finish(out, "ok", [out / "series_errors.parquet", out / "info.json"], t0=t0)


if __name__ == "__main__":
    main()
