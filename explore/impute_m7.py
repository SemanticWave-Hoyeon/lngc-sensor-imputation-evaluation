"""R06 M7: context length. Fleet SAITS with 256-min crops (as U3-U10) vs 512-min windows, and MOMENT DAPT
with its native 512-min context vs only the central 256 minutes visible. U10 data ('mean'), U10
draws, scenarios single and hard (U8 companions), gaps 16/32.

    python -m explore.impute_m7 --data <u10 dir>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import impute_u3, impute_u9
from .common import finish, protocol, run_dir
from .impute import L, load_recon, moment_fill
from .impute_bench4 import fit, robust_scaler
from .impute_u8 import corr_rows


def fleet_model(src, vessels, v, man, seed, crop):
    impute_u3.CROP = crop
    pool = np.concatenate([src[crop][s] for s in vessels if s != v and man["vessels"][s]["fleet"] == man["vessels"][v]["fleet"]])
    med, scale, keep = robust_scaler(pool)
    return fit("saits", impute_u3.norm_train(pool, scale, keep), seed), scale, keep


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    t0 = time.time()
    P = protocol(); B = P["U10"]; seed = int(B["model_seed"]); R_TH = float(P["U8"]["companion_r"])
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    vessels = list(man["vessels"])
    tags = sorted({n for v in vessels for n in man["vessels"][v]["channels"]})
    src = {}
    for crop in (256, 512):
        impute_u3.CROP = crop
        src[crop] = {v: impute_u3.to_union(impute_u3.crops(np.load(d / f"{v}_train.npy"), int(B["train_windows_per_vessel"]), seed),
                                           man["vessels"][v]["channels"], tags) for v in vessels}
    dapt = load_recon("tsfm__dapt")
    out = run_dir("m7__context"); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in vessels:
        names = man["vessels"][v]["channels"]; ti = np.array([tags.index(n) for n in names])
        fm = {c: fleet_model(src, vessels, v, man, seed, c) for c in (256, 512)}
        print(f"[m7] {v} models ready ({time.time() - t0:.0f}s)", flush=True)
        rng = np.random.default_rng(int(B["draw_seed"]))
        W = np.load(d / f"{v}.npy"); O = np.isfinite(W); Wu = impute_u3.to_union(W, names, tags)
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
                z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)
                hidden = np.zeros((len(wi), len(names)), bool)
                for i in range(len(wi)):
                    r = corr_rows(W[wi[i]], cj[i], O[wi[i], cj[i]] & ~gap1)
                    hidden[i, cj[i]] = True
                    if scen == "hard":
                        hidden[i] |= r >= R_TH
                preds = {}
                for c, (mdl, scale, keep) in fm.items():
                    impute_u9.CROP = c
                    res = impute_u9.run_all(W, O, Wu, wi, cj, ti, hidden, z, os_, mz, sv, gs, np.zeros_like(gs), keep, scale,
                                            mdl, dapt, L // 2 - c // 2)
                    preds[f"saits_fleet_{c}"] = res["saits_fleet"]
                    preds.setdefault("linear", res["linear"]); preds.setdefault("ridge5", res["ridge5"])
                    preds.setdefault("moment_512", res["moment_dapt"])
                ctx = np.zeros(L, bool); ctx[L // 2 - 128:L // 2 + 128] = True          # MOMENT sees 256 min only
                v256 = vis & ctx[None, :]
                m256 = moment_fill(dapt, np.where(v256, z, 0.0).astype(np.float32), v256 | gs, gs)
                with np.errstate(all="ignore"):
                    vz = np.where(vis, z, np.nan); lo_, hi_ = np.nanmin(vz, 1, keepdims=True), np.nanmax(vz, 1, keepdims=True)
                preds["moment_256"] = np.where(gs, np.clip(m256, 2 * lo_ - hi_, 2 * hi_ - lo_), 0.0)
                rel = sfull / sv[:, 0]
                for k, p in preds.items():
                    mae = np.abs(p[:, gap1] - z[:, gap1]).mean(1)
                    rows.append(pd.DataFrame({"vessel": v, "scenario": scen, "gap": g, "method": k, "window": wi,
                                              "channel": cj, "err": mae / rel, "err_vis": mae}))
                cur = pd.concat(rows[-len(preds):])
                print(f"[m7] {v} {scen} gap {g}: {len(wi)}", cur.groupby("method").err.mean().round(3).to_dict(), flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    finish(out, "ok", [out / "series_errors.parquet"], t0=t0)


if __name__ == "__main__":
    main()
