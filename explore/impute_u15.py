"""U15: key operational tags and fuel totals, U10 'mean' data (protocol addendum U15).

Part A, key groups: every usable tag of a key quantity group (impute_u8.KEY_GROUPS_U8) is a target; the
whole group AND the target's |r| >= companion_r companions are hidden over a centred 16/32-min gap.
Methods: linear, ridge5, ridge10, chronos2_uni, chronos2_cov (K = 10, from still-visible tags). Native MAE.
Part B, fuel totals: main-engine fuel mass-flow tags; one whole-logger outage per window with a length
drawn from the fleet's empirical gap lengths (2..160 min), centred. Methods: linear, chronos2_uni, and
'scaled' (gap filled with the mean of the visible minutes of the window). Error = |gap-sum(pred) -
gap-sum(true)| / window-sum(true) x 100 (% of the 512-min window total).

    python -m explore.impute_u15 --data <u10 dir> --gaps <u11_real_gaps.json>
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import CHRONOS2
from .common import finish, protocol, run_dir
from .impute import L, simple_fill
from .impute_u8 import KEY_GROUPS_U8, corr_rows, reg_fill
from .impute_u12 import c2_fill, cov_set, zstat

FUEL = r"/Engine/MainEngine\d?/Fuel(Gas|Oil)/Flow/MassFlow$"


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--gaps", required=True)
    a = ap.parse_args()
    t0 = time.time()
    from chronos import Chronos2Pipeline
    P = protocol(); C = P["U15"]; K = int(P["U12"]["n_covariates"]); R_TH = float(P["U8"]["companion_r"])
    pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda")
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    gl = json.loads(Path(a.gaps).read_text())
    out = run_dir("u15__key_fuel"); out.mkdir(parents=True, exist_ok=True)
    rowsA, rowsB = [], []
    for v, info in man["vessels"].items():
        names = info["channels"]; rng = np.random.default_rng([int(C["seed"]), sum(map(ord, v))])
        W = np.load(d / f"{v}.npy"); O = np.isfinite(W)
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        grp = np.full(len(names), -1)
        for gi, pat in enumerate(KEY_GROUPS_U8.values()):
            for c, n in enumerate(names):
                if grp[c] < 0 and re.search(pat, n):
                    grp[c] = gi
        gnames = np.array(list(KEY_GROUPS_U8) + [""])
        # ---------------------------------------------------------------- part A
        for g in (16, 32):
            s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
            wi, cj = np.where(rule & O[:, :, gap1].all(2) & (grp >= 0)[None, :])
            if len(wi) > int(C["max_key_series"]):
                k_ = rng.choice(len(wi), int(C["max_key_series"]), replace=False); wi, cj = wi[k_], cj[k_]
            recs, its_c, its_u, preds = [], [], [], {"linear": [], "ridge5": [], "ridge10": []}
            for w, c in zip(wi, cj):
                x = W[w, c]; os_ = O[w, c]; vis = os_ & ~gap1
                with np.errstate(all="ignore"):
                    mz = np.nanmedian(np.where(vis, x, np.nan)); sv = np.nanstd(np.where(vis, x, np.nan))
                if not (np.isfinite(sv) and sv > 1e-9):
                    continue
                z = np.where(os_, (x - mz) / sv, 0.0).astype(np.float32)
                r = corr_rows(W[w], c, vis)
                hid = (grp == grp[c]) | (r >= R_TH); hid[c] = True
                cand = ~hid & O[w][:, gap1].all(1)
                lin = simple_fill(z[None], os_[None], gap1[None], "linear")[0][gap1]
                zv = z[vis]; lo_, hi_ = zv.min(), zv.max(); wd = hi_ - lo_
                preds["linear"].append(lin)
                for k in (5, 10):
                    p, _ = reg_fill(W[w], c, gap1, vis, cand, k)
                    preds[f"ridge{k}"].append(lin if p is None else np.clip((p - mz) / sv, lo_ - wd, hi_ + wd))
                top = cov_set(W[w], c, vis, cand, K)
                cm, cs = zstat(W[w][top], O[w][top] & ~gap1[None, :])
                zt = np.where(vis, z, np.nan).astype(np.float32)
                its_c.append((zt, np.clip((W[w][top] - cm) / cs, -10, 10).astype(np.float32), s0))
                its_u.append((zt, np.zeros((0, L), np.float32), s0))
                recs.append((w, c, mz, sv, z[gap1], lo_, hi_, wd))
            if not recs:
                continue
            pc = c2_fill(pipe, its_c, g, K); pu = c2_fill(pipe, its_u, g, 0)
            for i, (w, c, mz, sv, zt, lo_, hi_, wd) in enumerate(recs):
                allp = {k: preds[k][i] for k in preds}
                allp["chronos2_cov"] = np.clip(pc[i], lo_ - wd, hi_ + wd); allp["chronos2_uni"] = np.clip(pu[i], lo_ - wd, hi_ + wd)
                for k, p in allp.items():
                    rowsA.append({"vessel": v, "gap": g, "window": int(w), "channel": int(c), "tag": names[c],
                                  "group": gnames[grp[c]], "method": k, "mae_native": float(np.abs(p - zt).mean() * sv)})
        # ---------------------------------------------------------------- part B
        lens = np.array([x for x in gl[info["fleet"]]["lengths"] if 2 <= x <= int(C["max_gap"])])
        fuel = [c for c, n in enumerate(names) if re.search(FUEL, n)]
        byg = {}
        for c in fuel:
            for w in range(len(W)):
                x = W[w, c]
                if O[w, c].mean() < 0.99 or np.nanmean(x) <= 0 or np.nanstd(x) <= 1e-9:
                    continue
                g = int(rng.choice(lens)); s0 = L // 2 - g // 2
                byg.setdefault(g, []).append((w, c, s0))
        for g, lst in byg.items():
            its = []
            for w, c, s0 in lst:
                x = W[w, c].astype(np.float64); gap = np.zeros(L, bool); gap[s0:s0 + g] = True
                vis = np.isfinite(x) & ~gap
                its.append((np.where(vis, x, np.nan).astype(np.float32), np.zeros((0, L), np.float32), s0))
            pu = c2_fill(pipe, its, g, 0)
            for i, (w, c, s0) in enumerate(lst):
                x = W[w, c].astype(np.float64); gap = np.zeros(L, bool); gap[s0:s0 + g] = True
                vis = np.isfinite(x) & ~gap; xv = x[vis]
                truth = np.nan_to_num(x[gap]); tot = np.nansum(np.where(gap, np.nan_to_num(x), x))
                lin = simple_fill(np.nan_to_num(x)[None], np.isfinite(x)[None], gap[None], "linear")[0][gap]
                fills = {"linear": lin, "chronos2_uni": np.clip(pu[i], xv.min() - (xv.max() - xv.min()), xv.max() + (xv.max() - xv.min())),
                         "scaled": np.full(g, xv.mean())}
                for k, p in fills.items():
                    rowsB.append({"vessel": v, "fleet": info["fleet"], "window": int(w), "channel": int(c), "tag": names[c], "gap": g,
                                  "method": k, "total_err_pct": float(abs(p.sum() - truth.sum()) / max(tot, 1e-9) * 100),
                                  "mae": float(np.abs(p - truth).mean())})
        print(f"[u15] {v}: key series {len([r for r in rowsA if r['vessel'] == v]) // 5}, fuel series "
              f"{len([r for r in rowsB if r['vessel'] == v]) // 3} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rowsA).to_parquet(out / "key_errors.parquet", index=False)
        pd.DataFrame(rowsB).to_parquet(out / "fuel_errors.parquet", index=False)
    finish(out, "ok", [out / "key_errors.parquet", out / "fuel_errors.parquet"], t0=t0)


if __name__ == "__main__":
    main()
