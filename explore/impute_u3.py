"""U3: fleet-pretrained multivariate masked imputer (SAITS, self-supervised, no labels) transferred to
a new vessel. Alpha vessels share ISO19848 tag names, so every vessel is mapped onto the union tag
layout (absent tags = NaN). Leave-one-vessel-out: the fleet model for a target never sees it.

  saits_fleet     trained on the other vessels' unlabeled windows only (zero target data)
  saits_fleetft   saits_fleet fine-tuned on FT_WINDOWS target windows (same masked objective)
  saits_small     SAITS from random init on the same FT_WINDOWS target windows
  linear, moment_dapt  recomputed on the same draws (U2H draw procedure and seed)

    python -m explore.impute_u3 --data <alpha_u2f dir>
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import finish, protocol, run_dir, write_json
from .impute import L, load_recon, moment_fill, simple_fill
from .impute_bench4 import CROP, GAPS, fit, inst_norm, predict, robust_scaler


def to_union(X, names, tags):
    """X (n, C, T) in vessel layout -> (n, D, T) in union layout."""
    idx = {t: i for i, t in enumerate(tags)}
    out = np.full((X.shape[0], len(tags), X.shape[2]), np.nan, np.float32)
    for c, n in enumerate(names):
        out[:, idx[n]] = X[:, c]
    return out


def crops(Tr, n, seed):
    r = np.random.default_rng(seed)
    pick = r.choice(len(Tr), min(n, len(Tr)), replace=False)
    st = r.integers(0, L - CROP + 1, len(pick))
    return np.stack([Tr[i, :, s:s + CROP] for i, s in zip(pick, st)])


def norm_train(C, scale, keep):
    C = C.copy(); C[:, ~keep, :] = np.nan
    Z = inst_norm(C, np.isfinite(C), scale)[0]
    Z[~np.isfinite(C)] = np.nan
    return Z.transpose(0, 2, 1)


KEY_GROUPS = {   # U6: quantity groups; every tag of a group is hidden together (no duplicate leaks)
    "ME fuel flow": r"MainEngine\d/Fuel(Gas|Oil)/Flow/MassFlow|MainEngine/Fuel.*/Total/MassFlowDay",
    "GE fuel flow": r"GeneratorEngine/Fuel(Gas|Oil)/Ge\d",
    "shaft power": r"Shaft/(Power|Torque)",
    "ME power/load": r"MainEngine\d?/(Power|Load)|MainEngine/Total/Load",
    "ship speed": r"GPS1/(Sog|Lostw)",
    "DG power": r"DieselGenerator\d/Power",
}
KEY_GROUPS_U7 = {   # FuelCast tag names
    "fuel flow": r"MomentaryFuel",
    "shaft power": r"ShaftPower|ShaftTorque",
    "rotation speed": r"RotationSpeed",
    "ship speed": r"SpeedOverGround|SpeedThroughWater",
}
KEY_GAPS = [16, 32, 64]
CHUNK = 400


def key_group_eval(v, names, tags, ti, W, O, Wu, rule, keep, scale, models, dapt, lo, t0, groups=None):
    """U6: per window and quantity group, hide ALL tags of the group over the gap (other groups
    visible) and score every usable tag of the group; errors kept in native units."""
    import re
    groups = groups or KEY_GROUPS
    grp = np.full(len(names), -1)
    for gi, pat in enumerate(groups.values()):
        for c, n in enumerate(names):
            if grp[c] < 0 and re.search(pat, n):
                grp[c] = gi
    out = []
    for g in KEY_GAPS:
        s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
        usable = rule & O[:, :, gap1].all(2) & (grp >= 0)[None, :]
        wi, cj = np.where(usable)
        xs, os_ = W[wi, cj], O[wi, cj]
        gs = np.tile(gap1, (len(wi), 1)); vis = os_ & ~gs
        with np.errstate(all="ignore"):
            mz = np.nanmedian(np.where(vis, xs, np.nan), 1, keepdims=True)
            sv = np.nanstd(np.where(vis, xs, np.nan), 1, keepdims=True)
            sfull = np.nanstd(np.where(os_, xs, np.nan), 1)
        ok = np.isfinite(sv[:, 0]) & (sv[:, 0] > 1e-9) & (sfull > 1e-9)
        wi, cj, xs, os_, gs, mz, sv, sfull = wi[ok], cj[ok], xs[ok], os_[ok], gs[ok], mz[ok], sv[ok], sfull[ok]
        z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)
        lin = simple_fill(z, os_, gs, "linear")
        preds = {"linear": lin, "moment_dapt": moment_fill(dapt, z, os_, gs)}
        uj = ti[cj]; gcrop = gap1[lo:lo + CROP]
        with np.errstate(all="ignore"):
            vz = np.where(os_ & ~gs, z, np.nan)
            lo_, hi_ = np.nanmin(vz, 1, keepdims=True), np.nanmax(vz, 1, keepdims=True)
        w_ = hi_ - lo_
        for k in models:
            preds[k] = np.zeros_like(z); preds[k + "_g"] = np.zeros_like(z)
        for b in range(0, len(wi), CHUNK):
            sl = slice(b, b + CHUNK); n_ = len(wi[sl])
            Craw = Wu[wi[sl]][:, :, lo:lo + CROP].copy()
            hide = np.zeros(Craw.shape, bool)
            for r_, c_ in enumerate(cj[sl]):
                hide[r_, ti[grp == grp[c_]]] = gcrop                    # the whole quantity group
            Craw[:, ~keep, :] = np.nan
            vis_c = np.isfinite(Craw) & ~hide
            Xb, cc, ss = inst_norm(Craw, vis_c, scale)
            Xb[~vis_c] = np.nan
            ri = np.arange(n_); u_ = uj[sl]
            for k, mdl in models.items():
                imp = predict(mdl, Xb.transpose(0, 2, 1)).transpose(0, 2, 1)
                nat = imp[ri, u_] * ss[ri, u_] + cc[ri, u_]
                pz = np.zeros((n_, L), np.float32); pz[:, lo:lo + CROP] = (nat - mz[sl]) / sv[sl]
                fb = ~keep[u_]; pz[fb] = lin[sl][fb]
                preds[k][sl] = np.where(gs[sl], pz, 0.0)
                preds[k + "_g"][sl] = np.where(gs[sl], np.clip(pz, lo_[sl] - w_[sl], hi_[sl] + w_[sl]), 0.0)
        names_a = np.array(names)
        gname = np.array(list(groups))[grp[cj]]
        for meth, pr in preds.items():
            mae_z = np.abs(pr[:, gap1] - z[:, gap1]).mean(1)                # in visible-std units
            out.append(pd.DataFrame({"vessel": v, "scenario": "group", "gap": g, "method": meth,
                                     "channel": cj, "window": wi, "tag": names_a[cj], "group": gname,
                                     "err": mae_z * sv[:, 0] / sfull, "mae_native": mae_z * sv[:, 0],
                                     "sfull": sfull, "fallback": ~keep[uj]}))
        cur = pd.concat(out[-len(preds):])
        print(f"[u6] {v} gap {g} done, {len(wi)} series ({time.time() - t0:.0f}s)",
              cur.groupby("method").err.mean().round(3).to_dict(), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--block", default="U3", help="U4/U5 = Gamma (in-domain model added)")
    ap.add_argument("--train_dir", default=None, help="U5: training windows live in another dir")
    ap.add_argument("--keyonly", action="store_true", help="U6: key-channel group outage, native units")
    a = ap.parse_args()
    t0 = time.time()
    P = protocol(); U = P["U3"]
    gamma = a.block in ("U4", "U5", "U7")                              # in-domain reference model added
    draw_seed = int(P[a.block]["seed"] if gamma else P["U2H"]["seed"])
    rec = "U7" if a.block == "U7" else "U4"                            # U5 reuses the U4 recipe
    seed = (int(P[rec]["seed"]) if gamma else int(U["seed"])) if a.seed is None else a.seed
    per_src = int(P[rec]["train_windows_per_vessel"] if gamma else U["source_windows_per_vessel"])
    nft = int(U["ft_windows"])
    out = run_dir({"U3": "u3__fleet", "U4": "u4__gamma", "U5": "u5__router", "U7": "u7__fuelcast"}[a.block] + ("__key" if a.keyonly else "") + ("" if a.seed is None else f"__s{a.seed}"))
    out.mkdir(parents=True, exist_ok=True)
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    vessels = [v for v, i in man["vessels"].items() if i["channels"]]
    td = Path(a.train_dir) if a.train_dir else d
    has_tr = [v for v in vessels if (td / f"{v}_train.npy").exists()]
    tags = sorted({n for v in vessels for n in man["vessels"][v]["channels"]})
    src_crops = {v: to_union(crops(np.load(td / f"{v}_train.npy"), per_src, seed), man["vessels"][v]["channels"], tags)
                 for v in has_tr}
    dapt = load_recon("tsfm__dapt")
    lo = L // 2 - CROP // 2
    rows, info = [], {"tags": len(tags), "sources": has_tr}
    for v in vessels:
        names = man["vessels"][v]["channels"]
        srcs = [s for s in has_tr if s != v]
        pool = np.concatenate([src_crops[s] for s in srcs])
        med, scale, keep = robust_scaler(pool)
        fleet = fit("saits", norm_train(pool, scale, keep), seed)
        models = {"saits_fleet": fleet}
        if v in has_tr:
            tgt = to_union(crops(np.load(td / f"{v}_train.npy"), nft, seed + 7), names, tags)
            Zt = norm_train(tgt, scale, keep)
            ft = copy.deepcopy(fleet); ft.epochs = int(U["ft_epochs"])
            ft.fit({"X": Zt[2:]}, {"X": np.where(np.random.default_rng(seed).random(Zt[:2].shape) < 0.1, np.nan, Zt[:2]),
                                   "X_ori": Zt[:2]})
            models["saits_fleetft"] = ft
            models["saits_small"] = fit("saits", Zt, seed)
            if gamma:                                                   # in-domain reference on all target windows
                Ta = to_union(crops(np.load(td / f"{v}_train.npy"), per_src, seed + 11), names, tags)
                models["saits_indomain"] = fit("saits", norm_train(Ta, scale, keep), seed)
        ti = np.array([tags.index(n) for n in names])
        info[v] = {"sources": srcs, "target_tags_kept": int(keep[ti].sum()), "target_tags": len(names)}
        print(f"[u3] {v} models ready, target tags kept {keep[ti].sum()}/{len(names)} ({time.time() - t0:.0f}s)", flush=True)

        rng = np.random.default_rng(draw_seed)                             # U3: identical draws to U2H
        W = np.load(d / f"{v}.npy"); O = np.isfinite(W)
        Wu = to_union(W, names, tags)
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        if a.keyonly:
            rows += key_group_eval(v, names, tags, ti, W, O, Wu, rule, keep, scale, models, dapt, lo, t0,
                                   KEY_GROUPS_U7 if a.block == "U7" else None)
            pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
            continue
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
                preds = {"linear": lin, "moment_dapt": moment_fill(dapt, z, os_, gs)}
                uj = ti[cj]                                                    # union index of the target series
                uw = np.unique(wi); pos = {u: i for i, u in enumerate(uw)}
                gcrop = gap1[lo:lo + CROP]
                if scen == "outage":
                    Craw = Wu[uw][:, :, lo:lo + CROP].copy(); ri = np.array([pos[w] for w in wi])
                    hide = np.zeros(Craw.shape, bool); hide[:, :, gcrop] = True
                else:
                    Craw = Wu[wi][:, :, lo:lo + CROP].copy(); ri = np.arange(len(wi))
                    hide = np.zeros(Craw.shape, bool); hide[ri, uj] = gcrop
                Craw[:, ~keep, :] = np.nan
                vis_c = np.isfinite(Craw) & ~hide
                Xb, cc, ss = inst_norm(Craw, vis_c, scale)
                Xb[~vis_c] = np.nan
                for k, mdl in models.items():
                    imp = predict(mdl, Xb.transpose(0, 2, 1)).transpose(0, 2, 1)
                    nat = imp[ri, uj] * ss[ri, uj] + cc[ri, uj]
                    p = np.zeros_like(z); p[:, lo:lo + CROP] = (nat - mz) / sv
                    p[~keep[uj]] = lin[~keep[uj]]                              # tag unseen in the fleet -> linear
                    preds[k] = np.where(gs, p, 0.0).astype(np.float32)
                    # U3b range guard: clip to the visible range of the series widened by its width
                    with np.errstate(all="ignore"):
                        vz = np.where(os_ & ~gs, z, np.nan)
                        lo_, hi_ = np.nanmin(vz, 1, keepdims=True), np.nanmax(vz, 1, keepdims=True)
                    w_ = hi_ - lo_
                    preds[k + "_g"] = np.where(gs, np.clip(p, lo_ - w_, hi_ + w_), 0.0).astype(np.float32)
                rel = sfull / sv[:, 0]
                vv = os_ & ~gs; pair = vv[:, 1:] & vv[:, :-1]
                vis_chg = ((np.diff(xs, axis=1) != 0) & pair).sum(1) / np.maximum(pair.sum(1), 1)
                for meth, pr in preds.items():
                    err = np.abs(pr[:, gap1] - z[:, gap1]).mean(1) / rel
                    rows.append(pd.DataFrame({"vessel": v, "scenario": scen, "gap": g, "method": meth,
                                              "channel": cj, "window": wi, "err": err, "rel": rel,
                                              "fallback": ~keep[uj], "vis_chg": vis_chg}))
            cur = pd.concat(rows[-2 * len(preds):])
            print(f"[u3] {v} gap {g} done ({time.time() - t0:.0f}s)",
                  cur.groupby(["scenario", "method"]).err.median().round(3).to_dict(), flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    write_json(out / "info.json", info)
    finish(out, "ok", [out / "series_errors.parquet", out / "info.json"], t0=t0)


if __name__ == "__main__":
    main()
