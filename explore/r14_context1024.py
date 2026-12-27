"""R14 (b): 1024-min versus 512-min context for the within-window ridge and Chronos-2 with covariates
(tag-and-companions scenario, threshold 0.95) on the R13 subsample windows of the Beta and Gamma vessels.

The 1024-min windows are rebuilt from the raw export with 256 extra minutes on each side of the original
512-min window, so the gap stays at the same absolute minutes; the rebuilt central 512 minutes are checked
against the stored U10 windows. Errors are normalised by the standard deviation of the observed 512-min
window in both cases.

    python explore/r14_context1024.py <raw export dir> data/u10_windows results_explore
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline  # import before the experiment modules (avoids a torch crash on macOS)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import explore.impute_u12 as U12  # noqa: E402
from explore.common import CHRONOS2  # noqa: E402
from explore.common import protocol  # noqa: E402
from explore.impute_u8 import corr_rows, reg_fill  # noqa: E402
from explore.impute_u12 import c2_fill, cov_set, zstat  # noqa: E402
from explore.shipdata_windows import FLEETS, build, months  # noqa: E402

RAW, D, R = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
L, K, TH, EXT, N_WIN = 512, 10, 0.95, 256, 40
B = protocol()["U10"]
man = json.loads((D / "manifest.json").read_text())
pipe = Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cpu")
fleet_of = {v: f for f, F in FLEETS.items() for v in F["vessels"]}
rows, checks = [], []


def fill(Xc, Oc, c, gs, sc, g):
    vm = Oc[c] & ~gs
    r = corr_rows(Xc, c, vm); hid = r >= TH; hid[c] = True
    cand = ~hid & Oc[:, gs].all(1)
    lin = np.interp(np.arange(sc, sc + g), [sc - 1, sc + g], [Xc[c, sc - 1], Xc[c, sc + g]])
    lo, hi = np.nanmin(Xc[c, vm]), np.nanmax(Xc[c, vm]); wd = hi - lo
    p5, _ = reg_fill(Xc, c, gs, vm, cand, 5)
    p5 = lin if p5 is None else np.clip(p5, lo - wd, hi + wd)
    m, sd = np.nanmedian(Xc[c, vm]), np.nanstd(Xc[c, vm]); sd = sd if sd > 1e-9 else 1.0
    z = np.where(vm, (Xc[c] - m) / sd, np.nan).astype(np.float32)
    top = cov_set(Xc, c, vm, cand, K)
    cm, cs = zstat(Xc[top], np.isfinite(Xc[top]) & ~gs[None, :])
    Cz = np.clip((Xc[top] - cm) / cs, -10, 10).astype(np.float32)
    U12.L = Xc.shape[1]
    c2 = c2_fill(pipe, [(z, Cz, sc)], g, K)[0] * sd + m
    U12.L = L
    return {"linear": lin, "ridge5": p5, "chronos2_cov": np.clip(c2, lo - wd, hi + wd)}


for v, info in man["vessels"].items():
    W = np.load(D / f"{v}.npy"); O = np.isfinite(W)
    names = info["channels"]; ends = pd.to_datetime(info["window_ends"])
    F = FLEETS[fleet_of[v]]
    mlist = months(pd.Timestamp(F["eval"][0]) - pd.Timedelta(days=1), pd.Timestamp(F["eval"][1]) + pd.Timedelta(days=1))
    M, _ = build(RAW, v, names, mlist)
    drng = np.random.default_rng(int(B["draw_seed"]))
    with np.errstate(all="ignore"):
        rule = (O.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)
    for g in (16, 32):                                      # U10 draw procedure, identical draws
        s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
        pl = np.zeros(L, bool); pl[s0 - g - 16:s0 - 16] = True
        pr = np.zeros(L, bool); pr[s0 + g + 16:s0 + 2 * g + 16] = True
        usable = rule & O[:, :, gap1 | pl | pr].all(2)
        wi0 = np.where(usable.any(1))[0]
        cj0 = np.array([drng.choice(np.where(usable[i])[0]) for i in wi0], dtype=int)
        sel = np.linspace(0, len(wi0) - 1, min(N_WIN, len(wi0))).astype(int)
        for w, c in zip(wi0[sel], cj0[sel]):
            e = ends[w]
            idx = pd.date_range(e - pd.Timedelta(minutes=L - 1 + EXT), e + pd.Timedelta(minutes=EXT), freq="min")
            X2 = M.reindex(idx).to_numpy(np.float32).T.astype(np.float64)
            core = X2[:, EXT:EXT + L]
            same = np.allclose(np.nan_to_num(core, nan=-1e9), np.nan_to_num(W[w].astype(np.float64), nan=-1e9), atol=1e-4)
            checks.append(same)
            X1 = W[w].astype(np.float64); x = X1[c]
            sfull = np.nanstd(x[np.isfinite(x)])
            if not (sfull > 1e-9) or not same:
                continue
            truth = x[gap1]
            for ctx, Xc in ((512, X1), (1024, X2)):
                sc = s0 + (EXT if ctx == 1024 else 0)
                gs = np.zeros(Xc.shape[1], bool); gs[sc:sc + g] = True
                for meth, p in fill(Xc, np.isfinite(Xc), c, gs, sc, g).items():
                    rows.append({"vessel": v, "window": int(w), "channel": int(c), "gap": g, "ctx": ctx, "method": meth,
                                 "err": float(np.abs(p - truth).mean() / sfull)})
    del M
    print(v, "done", len(rows), "core check ok", int(np.sum(checks)), "/", len(checks), flush=True)

A = pd.DataFrame(rows)
out = R / "r14"; out.mkdir(exist_ok=True); A.to_parquet(out / "context1024.parquet", index=False)


def geo(df, a, b):
    m = df.groupby(["vessel", "method"]).err.mean().unstack(); rr = m[a] / m[b]
    return round(float(np.exp(np.log(rr).mean())), 3), int((rr < 1).sum()), len(rr)


print("core windows identical:", int(np.sum(checks)), "/", len(checks))
for ctx in (512, 1024):
    a = A[A.ctx == ctx]
    print(f"ctx {ctx}: C2/ridge {geo(a, 'chronos2_cov', 'ridge5')}, C2/linear {geo(a, 'chronos2_cov', 'linear')}, ridge/linear {geo(a, 'ridge5', 'linear')}")
