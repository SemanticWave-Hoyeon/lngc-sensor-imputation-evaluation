"""R06 M3: how much CONTIGUOUS target history does an in-domain imputer need to match the fleet model?

U10 data. Target training data = U10 training windows of the target whose end falls in the first 7 / 30
days of its training period, or all of them (~120 days). Every SAITS variant gets the same optimiser
step budget (epochs = ceil(steps * batch / n), capped). Evaluation: U10 'mean' windows, 'hard'
scenario (U8 companions), gaps 16/32, same draws as U10.

    python -m explore.impute_m3 --data <u10 dir>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import finish, protocol, run_dir
from .impute import L, load_recon
from .impute_bench4 import robust_scaler
from .impute_u3 import crops, norm_train, to_union
from .impute_u8 import corr_rows
from .impute_u9 import run_all


def fit_budget(Z, seed, steps, init=None):
    n = len(Z); ep = max(5, min(400, math.ceil(steps * 32 / max(n - max(1, n // 10), 1))))
    if init is None:
        from pypots.imputation import SAITS
        from pypots.optim import Adam
        m = SAITS(n_steps=Z.shape[1], n_features=Z.shape[2], n_layers=2, d_model=128, n_heads=4, d_k=32, d_v=32,
                  d_ffn=256, dropout=0.1, epochs=ep, patience=max(6, ep // 10), batch_size=32,
                  optimizer=Adam(lr=1e-3), device="cuda")
    else:
        m = copy.deepcopy(init); m.epochs = ep; m.patience = max(6, ep // 10)
    rng = np.random.default_rng(seed); k = max(1, n // 10); idx = rng.permutation(n)
    tr, va = Z[idx[k:]], Z[idx[:k]]
    va_in = va.copy(); va_in[(rng.random(va.shape) < 0.1) & np.isfinite(va)] = np.nan
    m.fit({"X": tr}, {"X": va_in, "X_ori": va})
    return m, ep


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    t0 = time.time()
    P = protocol(); B = P["U10"]; M = P["M3"]
    seed = int(B["model_seed"]); steps = int(M["step_budget"]); R_TH = float(P["U8"]["companion_r"])
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    vessels = list(man["vessels"])
    tags = sorted({n for v in vessels for n in man["vessels"][v]["channels"]})
    trw = {v: np.load(d / f"{v}_train.npy") for v in vessels}
    src = {v: to_union(crops(trw[v], int(B["train_windows_per_vessel"]), seed), man["vessels"][v]["channels"], tags) for v in vessels}
    dapt = load_recon("tsfm__dapt")
    out = run_dir("m3__history"); out.mkdir(parents=True, exist_ok=True)
    lo = L // 2 - 128
    rows, info = [], {}
    for v in vessels:
        names = man["vessels"][v]["channels"]; fl = man["vessels"][v]["fleet"]
        pool = np.concatenate([src[s] for s in vessels if s != v and man["vessels"][s]["fleet"] == fl])
        med, scale, keep = robust_scaler(pool)
        models, eps = {}, {}
        models["saits_fleet"], eps["saits_fleet"] = fit_budget(norm_train(pool, scale, keep), seed, steps)
        ends = pd.to_datetime(man["vessels"][v]["train_window_ends"]); t_start = ends.min() - pd.Timedelta(minutes=L)
        for days in (7, 30, None):
            sel = np.ones(len(ends), bool) if days is None else (ends <= t_start + pd.Timedelta(days=days))
            Tw = trw[v][np.asarray(sel)]
            if len(Tw) < 3:
                continue
            Z = norm_train(to_union(crops(Tw, len(Tw), seed + 3), names, tags), scale, keep)
            tag = f"saits_own_{days or 'all'}"
            models[tag], eps[tag] = fit_budget(Z, seed, steps)
            if days == 7:
                models["saits_fleetft_7"], eps["saits_fleetft_7"] = fit_budget(Z, seed, steps // 4, init=models["saits_fleet"])
            info.setdefault(v, {})[tag] = int(sel.sum())
        info[v]["epochs"] = eps
        print(f"[m3] {v} models {list(models)} windows {info[v]} ({time.time() - t0:.0f}s)", flush=True)
        ti = np.array([tags.index(n) for n in names])
        rng = np.random.default_rng(int(B["draw_seed"]))
        W = np.load(d / f"{v}.npy"); O = np.isfinite(W); Wu = to_union(W, names, tags)
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        for g in (16, 32):                                  # same draw procedure as U9/U10 (gap loop order)
            s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
            pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
            pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
            usable = rule & O[:, :, gap1 | pl | pr].all(2)
            wi = np.where(usable.any(1))[0]
            cj = np.array([rng.choice(np.where(usable[i])[0]) for i in wi], dtype=int)
            xs, os_ = W[wi, cj], O[wi, cj]
            gs = np.tile(gap1, (len(wi), 1)); vis = os_ & ~gs
            with np.errstate(all="ignore"):
                mz = np.nanmedian(np.where(vis, xs, np.nan), 1, keepdims=True)
                sv = np.nanstd(np.where(vis, xs, np.nan), 1, keepdims=True)
                sfull = np.nanstd(np.where(os_, xs, np.nan), 1)
            ok = np.isfinite(sv[:, 0]) & (sv[:, 0] > 1e-9) & (sfull > 1e-9)
            wi, cj, xs, os_, gs, mz, sv, sfull = wi[ok], cj[ok], xs[ok], os_[ok], gs[ok], mz[ok], sv[ok], sfull[ok]
            z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)
            hidden = np.zeros((len(wi), len(names)), bool)
            for i in range(len(wi)):
                r = corr_rows(W[wi[i]], cj[i], O[wi[i], cj[i]] & ~gap1)
                hidden[i, cj[i]] = True; hidden[i] |= r >= R_TH
            preds = {}
            for k, mdl in models.items():
                res = run_all(W, O, Wu, wi, cj, ti, hidden, z, os_, mz, sv, gs, np.zeros_like(gs), keep, scale, mdl, dapt, lo)
                preds[k] = res["saits_fleet"]
                preds.setdefault("linear", res["linear"]); preds.setdefault("ridge5", res["ridge5"])
            rel = sfull / sv[:, 0]
            for k, p in preds.items():
                mae = np.abs(p[:, gap1] - z[:, gap1]).mean(1)
                rows.append(pd.DataFrame({"vessel": v, "fleet": fl, "gap": g, "method": k, "window": wi, "channel": cj,
                                          "err": mae / rel, "err_vis": mae}))
            cur = pd.concat(rows[-len(preds):])
            print(f"[m3] {v} gap {g}: {len(wi)} series", cur.groupby("method").err.mean().round(3).to_dict(), flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str))
    finish(out, "ok", [out / "series_errors.parquet"], t0=t0)


if __name__ == "__main__":
    main()
