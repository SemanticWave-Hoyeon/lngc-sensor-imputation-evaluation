"""RV1-3: training budget of the scratch controls (protocol addendum RV1_3).

Each run trains a randomly initialised Chronos-2 architecture (5.2 M or full size) on the ship training
series for a given number of steps, keeps the best-validation checkpoint and is evaluated on the U10 windows
exactly as U14. One sub-directory per run, so finished runs survive an interruption.

    python -m explore.rv1_budget --u10 data/u10_windows --alpha data/alpha_u2f [--only small_20k,...]
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .common import CHRONOS2, protocol, run_dir
from .impute import L
from .impute_u12 import ft_items
from .impute_u14 import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u10", required=True); ap.add_argument("--alpha", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    t0 = time.time()
    import torch
    from chronos import Chronos2Pipeline
    from chronos.chronos2.model import Chronos2Model
    from transformers import TrainerCallback
    P = protocol(); B = P["U10"]; C = P["RV1_3"]; K = int(P["U12"]["n_covariates"]); R_TH = float(P["U8"]["companion_r"])
    X = P["R08X"]
    root = run_dir("rv1_budget"); root.mkdir(parents=True, exist_ok=True)
    d10, dk = Path(a.u10), Path(a.alpha)
    man = json.loads((d10 / "manifest.json").read_text(encoding="utf-8"))
    srcs = [d10 / f"{v}_train.npy" for v in man["vessels"]] + sorted(dk.glob("*_train.npy"))
    base = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda")
    only = [s for s in a.only.split(",") if s]
    cache = {}
    for run in C["runs"]:
        name = run["name"]
        if only and name not in only:
            continue
        out = root / name
        if (out / "series_errors.parquet").exists():
            print(f"[rv1-3] {name}: done already", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        spv = int(run["series_per_vessel"])
        if spv not in cache:
            cache.clear(); gc.collect()
            rng = np.random.default_rng(int(C["seed"]))
            items = []
            for f in srcs:
                items += ft_items(np.load(f, mmap_mode="r"), rng, spv, K, 10.0)
            idx = np.random.default_rng(int(C["seed"])).permutation(len(items))
            nv = min(int(len(items) * float(C["val_frac"])), 4300)
            cache[spv] = ([items[i] for i in idx[nv:]], [items[i] for i in idx[:nv]])
            print(f"[rv1-3] {len(items)} series from {len(srcs)} vessels, {nv} for validation "
                  f"({time.time() - t0:.0f}s)", flush=True)
        tr, val = cache[spv]
        torch.manual_seed(int(C["seed"]))
        if run["size"] == "small":
            cfg = copy.deepcopy(base.model.config)
            for k_, v_ in X["small_config"].items():
                setattr(cfg, k_, int(v_))
            pipe = Chronos2Pipeline(model=Chronos2Model(cfg).to(base.model.device))
        elif run["size"] == "finetune":                    # full fine-tuning of the pretrained weights
            pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda")
        else:
            pipe = Chronos2Pipeline(model=Chronos2Model(copy.deepcopy(base.model.config)).to(base.model.device))
            same = np.mean([bool(torch.equal(p0, p1)) for p0, p1 in zip(base.model.parameters(), pipe.model.parameters())])
            print(f"[rv1-3] {name}: share of tensors identical to the pretrained weights {same:.3f}", flush=True)
            assert same < 0.05, "full-size model was not re-initialised"
        npar = sum(p.numel() for p in pipe.model.parameters())
        hist = []

        class Rec(TrainerCallback):
            def on_evaluate(self, args, state, control, metrics=None, **kw):
                if metrics and "eval_loss" in metrics:
                    hist.append((state.global_step, float(metrics["eval_loss"])))
                    print(f"[rv1-3] {name} step {state.global_step}: val loss {metrics['eval_loss']:.4f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
        ev = int(run["eval_steps"])
        res = pipe.fit(tr, prediction_length=32, validation_inputs=val, finetune_mode="full",
                       learning_rate=float(run["lr"]), num_steps=int(run["steps"]), batch_size=int(C["batch"]),
                       context_length=L, output_dir=str(out / "train"), remove_printer_callback=True,
                       callbacks=[Rec()], seed=int(C["seed"]), eval_steps=ev, save_steps=ev, disable_tqdm=True)
        (out / "val.json").write_text(json.dumps({"params": npar, "n_train": len(tr), "n_val": len(val), "hist": hist}))
        best = min(hist, key=lambda h: h[1])
        print(f"[rv1-3] {name}: {npar / 1e6:.1f} M params, best val loss {best[1]:.4f} at step {best[0]} "
              f"({time.time() - t0:.0f}s)", flush=True)
        del pipe
        evaluate(man, d10, B, K, R_TH, base, {"scratch": res}, out, t0)
        shutil.rmtree(out / "train", ignore_errors=True)
        del res; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
