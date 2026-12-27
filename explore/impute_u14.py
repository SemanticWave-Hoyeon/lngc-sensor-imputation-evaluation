"""U14: is it the Chronos-2 ARCHITECTURE or its large-scale PRETRAINING? (protocol addendum U14)

  chronos2_cov          pretrained Chronos-2, zero-shot (as U12)
  chronos2_scratch_cov  same architecture, random initial weights, trained only on our ship data
  chronos2_fullft_cov   pretrained Chronos-2, FULL fine-tuning on our ship data (longer than U12's LoRA)
Ship training data = the training windows of all fleets, all from before every evaluation period
(Alpha U2H training windows; Beta 2026-01..04 and Gamma 2026-04..07 U10 training windows), a random
channel as target and its K best-correlated tags as known-future covariates, half time-reversed.
The training set includes earlier history of the evaluated Beta/Gamma vessels (favours the ship-trained
models). Evaluation: U10 'mean' windows, U10 draws, single + hard, gaps 16/32, plus linear / ridge5.

    python -m explore.impute_u14 --u10 <u10 dir> --alpha <alpha_u2f dir>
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
from .impute import L, simple_fill
from .impute_u8 import corr_rows, reg_fill
from .impute_u12 import c2_fill, cov_set, ft_items, zstat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u10", required=True); ap.add_argument("--alpha", required=True)
    ap.add_argument("--seed", type=int, default=None, help="R08: override the U14 seed (series draw and trainer)")
    ap.add_argument("--tag", default="", help="R08: suffix of the output directory")
    ap.add_argument("--small", action="store_true", help="R08 M2: tuned smaller re-initialised architecture only")
    a = ap.parse_args()
    t0 = time.time()
    from chronos import Chronos2Pipeline
    P = protocol(); B = P["U10"]; C = dict(P["U14"]); K = int(P["U12"]["n_covariates"]); R_TH = float(P["U8"]["companion_r"])
    if a.seed is not None:
        C["seed"] = a.seed
    tk = {"seed": int(C["seed"])} if a.seed is not None else {}
    out = run_dir("u14__arch_vs_pretrain" + a.tag); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(C["seed"]))
    items = []
    d10, dk = Path(a.u10), Path(a.alpha)
    srcs = [d10 / f"{v}_train.npy" for v in json.loads((d10 / "manifest.json").read_text())["vessels"]]
    srcs += sorted(dk.glob("*_train.npy"))
    for f in srcs:
        items += ft_items(np.load(f, mmap_mode="r"), rng, int(C["series_per_vessel"]), K, 10.0)
    print(f"[u14] {len(items)} training series from {len(srcs)} vessels ({time.time() - t0:.0f}s)", flush=True)
    base = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda")
    import torch
    if a.small:
        models = small_scratch(base, items, P["R08X"], K, out, t0)
    else:
        models = None
    full = None if a.small else base.fit(items, prediction_length=32, finetune_mode="full", learning_rate=float(C["fullft_lr"]),
                    num_steps=int(C["fullft_steps"]), batch_size=int(C["batch"]), context_length=L,
                    output_dir=str(out / "fullft"), remove_printer_callback=True, **tk)
    if models is None:
        models = big_scratch(base, full, items, C, tk, out, t0)
    man = json.loads((d10 / "manifest.json").read_text(encoding="utf-8"))
    evaluate(man, d10, B, K, R_TH, base, models, out, t0)


def big_scratch(base, full, items, C, tk, out, t0):
    from chronos import Chronos2Pipeline
    import torch
    print(f"[u14] full fine-tune done ({time.time() - t0:.0f}s)", flush=True)
    scr0 = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda")
    if tk:
        torch.manual_seed(tk["seed"])
    scr0.model.apply(scr0.model._init_weights)                      # same architecture, random weights
    diff = np.mean([float((p0 - p1).abs().mean()) for p0, p1 in zip(base.model.parameters(), scr0.model.parameters())])
    same = np.mean([bool(torch.equal(p0, p1)) for p0, p1 in zip(base.model.parameters(), scr0.model.parameters())])
    print(f"[u14] re-init check: mean |w_pre - w_scratch| {diff:.4f}, share of identical tensors {same:.3f}", flush=True)
    assert same < 0.05, "re-initialisation left the pretrained weights in place (library version); build the model from its config instead"
    scratch = scr0.fit(items, prediction_length=32, finetune_mode="full", learning_rate=float(C["scratch_lr"]),
                       num_steps=int(C["scratch_steps"]), batch_size=int(C["batch"]), context_length=L,
                       output_dir=str(out / "scratch"), remove_printer_callback=True, **tk)
    print(f"[u14] scratch training done ({time.time() - t0:.0f}s)", flush=True)
    return {"chronos2_fullft_cov": full, "chronos2_scratch_cov": scratch}


def small_scratch(base, items, X, K, out, t0):
    """R08 M2: smaller Chronos-2 architecture from random weights; learning rate chosen on held-out training
    series (validation loss, best checkpoint), then repeated with further seeds at the chosen rate."""
    import copy
    import torch
    from chronos import Chronos2Pipeline
    from chronos.chronos2.model import Chronos2Model
    from transformers import TrainerCallback
    rng = np.random.default_rng(int(X["seed"]))
    idx = rng.permutation(len(items)); nv = int(len(items) * float(X["val_frac"]))
    val = [items[i] for i in idx[:nv]]; tr = [items[i] for i in idx[nv:]]
    cfg = copy.deepcopy(base.model.config)
    for k_, v_ in X["small_config"].items():
        setattr(cfg, k_, int(v_))

    def train(lr, seed, tag):
        torch.manual_seed(seed)
        m = Chronos2Model(copy.deepcopy(cfg)).to(base.model.device)
        pipe = Chronos2Pipeline(model=m)
        npar = sum(p.numel() for p in m.parameters())
        ev = int(X["eval_steps"])
        hist = []

        class Rec(TrainerCallback):
            def on_evaluate(self, args, state, control, metrics=None, **kw):
                if metrics and "eval_loss" in metrics:
                    hist.append((state.global_step, float(metrics["eval_loss"])))
        res = pipe.fit(tr, prediction_length=32, validation_inputs=val, finetune_mode="full", learning_rate=lr,
                       num_steps=int(X["max_steps"]), batch_size=int(X["batch"]), context_length=L,
                       output_dir=str(out / tag), remove_printer_callback=True, callbacks=[Rec()], seed=seed,
                       eval_steps=ev, save_steps=ev)
        (out / f"{tag}_val.json").write_text(json.dumps(hist))
        best = min(h[1] for h in hist) if hist else float("nan")
        print(f"[r08] small scratch lr {lr:g} seed {seed}: {npar / 1e6:.1f} M params, best val loss {best:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        return res, best
    sweep = {}
    for lr in X["lrs"]:
        sweep[float(lr)] = train(float(lr), int(X["seed"]), f"small_lr{lr}")
    lr_best = min(sweep, key=lambda k: sweep[k][1])
    print(f"[r08] chosen learning rate {lr_best:g}", flush=True)
    (out / "sweep.json").write_text(json.dumps({str(k): v[1] for k, v in sweep.items()} | {"chosen": lr_best}))
    models = {f"c2small_scratch_s{int(X['seed'])}": sweep[lr_best][0]}
    for sd in X["extra_seeds"]:
        models[f"c2small_scratch_s{int(sd)}"] = train(lr_best, int(sd), f"small_best_s{sd}")[0]
    return models


def evaluate(man, d10, B, K, R_TH, base, models, out, t0):
    rows = []
    for v, info in man["vessels"].items():
        names = info["channels"]
        drng = np.random.default_rng(int(B["draw_seed"]))
        W = np.load(d10 / f"{v}.npy"); O = np.isfinite(W)
        with np.errstate(all="ignore"):
            rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
        for g in (16, 32):                                            # U10 draw procedure
            s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
            pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
            pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
            usable = rule & O[:, :, gap1 | pl | pr].all(2)
            wi0 = np.where(usable.any(1))[0]
            cj0 = np.array([drng.choice(np.where(usable[i])[0]) for i in wi0], dtype=int)
            for scen in ("single", "hard"):
                wi, cj = wi0, cj0
                xs, os_ = W[wi, cj], O[wi, cj]
                gs = np.tile(gap1, (len(wi), 1))
                with np.errstate(all="ignore"):
                    vis = os_ & ~gs
                    mz = np.nanmedian(np.where(vis, xs, np.nan), 1, keepdims=True)
                    sv = np.nanstd(np.where(vis, xs, np.nan), 1, keepdims=True)
                    sfull = np.nanstd(np.where(os_, xs, np.nan), 1)
                ok = np.isfinite(sv[:, 0]) & (sv[:, 0] > 1e-9) & (sfull > 1e-9)
                wi, cj, xs, os_, gs, mz, sv, sfull = wi[ok], cj[ok], xs[ok], os_[ok], gs[ok], mz[ok], sv[ok], sfull[ok]
                vis = os_ & ~gs
                n = len(wi)
                z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)
                lin = simple_fill(z, os_, gs, "linear")
                preds = {"linear": lin, "ridge5": lin.copy()}
                its = []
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
                    its.append((np.where(vis[i], z[i], np.nan).astype(np.float32),
                                np.clip((X[top] - cm) / cs, -10, 10).astype(np.float32), s0))
                for name, pipe in [("chronos2_cov", base)] + list(models.items()):
                    pz = np.zeros_like(z); pz[:, gap1] = c2_fill(pipe, its, g, K); preds[name] = pz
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
                    rows.append(pd.DataFrame({"vessel": v, "fleet": info["fleet"], "scenario": scen, "gap": g, "method": k,
                                              "window": wi, "channel": cj, "err": mae / rel, "err_vis": mae}))
                cur = pd.concat(rows[-len(preds):])
                print(f"[u14] {v} {scen} gap {g}: {n}", cur.groupby("method").err.mean().round(3).to_dict(), flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out / "series_errors.parquet", index=False)
    finish(out, "ok", [out / "series_errors.parquet"], t0=t0)


if __name__ == "__main__":
    main()
