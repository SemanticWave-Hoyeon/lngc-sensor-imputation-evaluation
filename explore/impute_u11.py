"""U11: realistic whole-logger outages on the U10 'mean' windows (protocol addendum U11).

One gap per window, length drawn from the fleet's empirical gap lengths (2..max_gap min), centred.
Univariate candidates (an outage hides every tag): linear, kalman_ll, moment_dapt; svs picks per
series by two pseudo-gaps of the same length next to the real gap (real gap hidden).

    python -m explore.impute_u11 --data <u10 dir> --gaps <u11_real_gaps.json>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import CHRONOS2
from .common import finish, protocol, run_dir
from .impute import L, load_recon, moment_fill, simple_fill
from .impute_bench2 import ll_kalman_fill

CANDS = ["linear", "kalman_ll", "moment_dapt"]
C2 = None                                     # U13: Chronos-2 pipeline when --chronos


def c2_uni(z, vis, seg):
    """Univariate Chronos-2, forward from the left and backward from the right context, blended
    linearly over the gap; batched over series that share a gap length."""
    out = np.zeros_like(z)
    starts = seg.argmax(1); lens = seg.sum(1)
    for g in np.unique(lens):
        rows = np.where(lens == g)[0]
        items = []
        for i in rows:
            a0 = starts[i]
            items.append(np.where(vis[i, :a0], z[i, :a0], np.nan).astype(np.float32))
            items.append(np.ascontiguousarray(np.where(vis[i, a0 + g:], z[i, a0 + g:], np.nan)[::-1].astype(np.float32)))
        _, m = C2.predict_quantiles(items, prediction_length=int(g), quantile_levels=[0.5], batch_size=512)
        w = 1.0 - (np.arange(g) + 0.5) / g
        for j, i in enumerate(rows):
            f = m[2 * j].float().cpu().numpy().reshape(-1)[:g]; r = m[2 * j + 1].float().cpu().numpy().reshape(-1)[:g][::-1]
            out[i, starts[i]:starts[i] + g] = w * f + (1 - w) * r
    return out


def fill_all(z, vis, seg, dapt):
    """z (n, L) z-scored series; vis visible minutes; seg (n, L) minutes to predict."""
    obs = vis | seg
    res = {"linear": simple_fill(z, obs, seg, "linear"),
           "kalman_ll": ll_kalman_fill(np.where(vis, z, 0.0), obs, seg),
           "moment_dapt": moment_fill(dapt, np.where(vis, z, 0.0).astype(np.float32), obs, seg)}
    if C2 is not None:
        res["chronos2_uni"] = c2_uni(z, vis, seg)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gaps", required=True)
    ap.add_argument("--chronos", action="store_true", help="U13: add univariate Chronos-2 as a candidate")
    a = ap.parse_args()
    global C2, CANDS
    if a.chronos:
        from chronos import Chronos2Pipeline
        C2 = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda")
        CANDS = CANDS + ["chronos2_uni"]
    t0 = time.time()
    U = protocol()["U11"]; G = int(U["max_gap"]); K = int(U["channels_per_window"])
    gl = json.loads(Path(a.gaps).read_text())
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    dapt = load_recon("tsfm__dapt")
    out = run_dir("u13__realgaps_c2" if a.chronos else "u11__realgaps"); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v, info in man["vessels"].items():
        rng = np.random.default_rng([int(U["seed"]), sum(map(ord, v))])
        lens = np.array([x for x in gl[info["fleet"]]["lengths"] if 2 <= x <= G])
        W = np.load(d / f"{v}.npy"); O = np.isfinite(W)
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        recs = []
        for w in range(len(W)):
            g = int(rng.choice(lens)); s0 = L // 2 - g // 2
            real = np.zeros(L, bool); real[s0:s0 + g] = True
            pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
            pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
            ok = np.where(rule[w] & O[w][:, real | pl | pr].all(1))[0]
            if len(ok) == 0:
                continue
            for c in rng.choice(ok, min(K, len(ok)), replace=False):
                recs.append((w, int(c), g, real, pl, pr))
        n = len(recs)
        if n == 0:
            continue
        xs = np.stack([W[w, c] for w, c, *_ in recs]); os_ = np.isfinite(xs)
        real = np.stack([r[3] for r in recs]); pl = np.stack([r[4] for r in recs]); pr = np.stack([r[5] for r in recs])
        vis = os_ & ~real
        with np.errstate(all="ignore"):
            mz = np.nanmedian(np.where(vis, xs, np.nan), 1, keepdims=True)
            sv = np.nanstd(np.where(vis, xs, np.nan), 1, keepdims=True)
            sfull = np.nanstd(np.where(os_, xs, np.nan), 1)
        keep = np.isfinite(sv[:, 0]) & (sv[:, 0] > 1e-9) & (sfull > 1e-9)
        sel = np.where(keep)[0]
        xs, os_, real, pl, pr, vis, mz, sv, sfull = xs[sel], os_[sel], real[sel], pl[sel], pr[sel], vis[sel], mz[sel], sv[sel], sfull[sel]
        meta = [recs[i] for i in sel]
        z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)
        pred = fill_all(z, vis, real, dapt)
        perr = []
        for pg in (pl, pr):
            pp = fill_all(z, vis & ~pg, pg, dapt)
            perr.append(np.stack([np.where(pg, np.abs(pp[k] - z), 0).sum(1) / pg.sum(1) for k in CANDS], 1))
        perr = (perr[0] + perr[1]) / 2
        stack = np.stack([pred[k] for k in CANDS], 1)
        idx = np.arange(len(z))
        pred["svs"] = stack[idx, perr.argmin(1)]
        pred["svs_noSSL"] = stack[idx, perr[:, :2].argmin(1)]
        rel = sfull / sv[:, 0]
        gl_ = np.array([m[2] for m in meta])
        for k, p in pred.items():
            mae = np.where(real, np.abs(p - z), 0).sum(1) / real.sum(1)
            rows.append(pd.DataFrame({"vessel": v, "fleet": info["fleet"], "method": k, "window": [m[0] for m in meta],
                                      "channel": [m[1] for m in meta], "gap": gl_, "err": mae / rel, "err_vis": mae,
                                      "pick": np.array(CANDS)[perr.argmin(1)]}))
        cur = pd.concat(rows[-len(pred):])
        print(f"[u11] {v}: {len(z)} series, gap p50 {np.median(gl_):.0f} ({time.time() - t0:.0f}s)",
              cur.groupby("method").err.mean().round(4).to_dict(), flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    finish(out, "ok", [out / "series_errors.parquet"], t0=t0)


if __name__ == "__main__":
    main()
