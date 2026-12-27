"""R08 M7: wall-clock inference time per series for every imputer, on the GPU and on the CPU.
R09 N5: covariate selection (correlation scan) is timed for Chronos-2 as for the ridge regression; ridge10 added.

One U10 evaluation vessel, n series with a centred 32-min gap (tag-and-companions scenario), batched as in
the experiments. Each method is run once for warm-up and then `reps` times; the median is reported as
milliseconds per series. Training cost is not included.

    python -m explore.timing_r08 --data <u10 dir> --vessel Gamma-2 --n 256
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from . import impute
from .common import CHRONOS2
from .common import run_dir
from .impute import L, load_recon, moment_fill, simple_fill
from .impute_bench2 import ll_kalman_fill
from .impute_u8 import corr_rows, reg_fill
from .impute_u12 import c2_fill, cov_set, zstat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--vessel", default="Gamma-2")
    ap.add_argument("--n", type=int, default=256); ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    from chronos import Chronos2Pipeline
    d = Path(a.data); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    W = np.load(d / f"{a.vessel}.npy"); O = np.isfinite(W)
    g = 32; s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
    with np.errstate(all="ignore"):
        rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9) & O[:, :, gap1].all(2)
    rng = np.random.default_rng(0)
    wi, cj = np.where(rule); k_ = rng.choice(len(wi), min(a.n, len(wi)), replace=False); wi, cj = wi[k_], cj[k_]
    n = len(wi); K = 10
    xs, os_ = W[wi, cj], O[wi, cj]; gs = np.tile(gap1, (n, 1)); vis = os_ & ~gs
    with np.errstate(all="ignore"):
        mz = np.nanmedian(np.where(vis, xs, np.nan), 1, keepdims=True); sv = np.nanstd(np.where(vis, xs, np.nan), 1, keepdims=True)
    sv = np.where(sv > 1e-9, sv, 1.0)
    z = np.where(os_, (xs - mz) / sv, 0.0).astype(np.float32)

    def ridge(k):
        for i in range(n):
            X = W[wi[i]]; vm = O[wi[i], cj[i]] & ~gap1
            r = corr_rows(X, cj[i], vm); hid = r >= 0.95; hid[cj[i]] = True
            reg_fill(X, cj[i], gap1, vm, ~hid & O[wi[i]][:, gap1].all(1), k)

    def c2_items(k):
        its = []
        for i in range(n):
            X = W[wi[i]]; vm = O[wi[i], cj[i]] & ~gap1
            r = corr_rows(X, cj[i], vm); hid = r >= 0.95; hid[cj[i]] = True
            zt = np.where(vis[i], z[i], np.nan).astype(np.float32)
            if k:
                top = cov_set(X, cj[i], vm, ~hid & O[wi[i]][:, gap1].all(1), k)
                cm, cs = zstat(X[top], np.isfinite(X[top]) & ~gap1[None, :])
                its.append((zt, np.clip((X[top] - cm) / cs, -10, 10).astype(np.float32), s0))
            else:
                its.append((zt, np.zeros((0, L), np.float32), s0))
        return its

    def timed(f):
        f()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts = []
        for _ in range(a.reps):
            t = time.perf_counter(); f()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        return 1000 * float(np.median(ts)) / n

    res = {"n_series": n, "gap": g, "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "ms_per_series": {}}
    R = res["ms_per_series"]
    R["linear|cpu"] = timed(lambda: simple_fill(z, os_, gs, "linear"))
    R["kalman_ll|cpu"] = timed(lambda: ll_kalman_fill(np.where(vis, z, 0.0), os_, gs))
    R["ridge5|cpu"] = timed(lambda: ridge(5))
    R["ridge10|cpu"] = timed(lambda: ridge(10))
    zin = np.where(vis, z, 0.0).astype(np.float32)
    for dev in ("cuda", "cpu"):
        impute.DEV = torch.device(dev)
        m = load_recon("tsfm__dapt").to(dev)
        R[f"moment_small|{dev}"] = timed(lambda: moment_fill(m, zin, os_, gs))
        del m
        pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map=dev)
        R[f"chronos2_uni|{dev}"] = timed(lambda: c2_fill(pipe, c2_items(0), g, 0))
        R[f"chronos2_cov|{dev}"] = timed(lambda: c2_fill(pipe, c2_items(K), g, K))
        res[f"chronos2_params_M"] = sum(p.numel() for p in pipe.model.parameters()) / 1e6
        del pipe
        if dev == "cuda":
            res["gpu_peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
        print(json.dumps(res, indent=1), flush=True)
    out = run_dir("r08__timing"); out.mkdir(parents=True, exist_ok=True)
    (out / "timing.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
