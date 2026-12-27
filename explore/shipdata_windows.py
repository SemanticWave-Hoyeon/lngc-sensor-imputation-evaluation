"""U10 / M8: evaluation and training windows from the raw monthly export
(<raw export dir>/<VESSEL>/<YYYY>/<MM>/<YYYY>_<MM>_<VESSEL>.parquet, string-typed values).

Fleets, vessels, evaluation periods and training months are read from the fleet configuration:
$FLEETS_CONFIG, else configs/fleets.yaml, else configs/fleets.example.yaml (placeholder names).

Per vessel: numeric tags -> 1-min grids in two versions built from the same raw samples:
  mean  1-min mean of the 10 s / 15 s samples
  snap  first sample of each minute (mimics a 1-min snapshot export)
Evaluation windows inside the U10 evaluation period, training windows inside the fleet-training
months; coverage rule as for fleet Alpha (>= 90% of minutes carry any value). Channel set = tags with >= 95%
observed and non-constant in >= 50% of the evaluation windows (mean version).

    python explore/shipdata_windows.py <raw export dir> <out dir> [VESSEL ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

L = 512


def load_fleets(path=None):
    """Fleet configuration: {fleet key: {"vessels": [...], "eval": (start, stop), "train_months": [...]}}."""
    cfg = Path(__file__).resolve().parents[1] / "configs"
    p = Path(path or os.environ.get("FLEETS_CONFIG") or (cfg / "fleets.yaml" if (cfg / "fleets.yaml").exists() else cfg / "fleets.example.yaml"))
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))["fleets"]
    return {k: {"vessels": [str(v) for v in F["vessels"]], "eval": tuple(str(d) for d in F["eval"]),
                "train_months": [str(m) for m in F["train_months"]]} for k, F in raw.items()}


FLEETS = load_fleets()


def months(a, b):
    return [p.strftime("%Y-%m") for p in pd.period_range(pd.Timestamp(a), pd.Timestamp(b) - pd.Timedelta(minutes=1), freq="M")]


def month_file(root, v, ym):
    y, m = ym.split("-")
    f = glob.glob(str(root / v / y / m / f"{y}_{m}_{v}.parquet"))
    return f[0] if f else None


def numeric_columns(f):
    """Tags whose non-null values are >= 95% numeric in a 30k-row sample of one file."""
    s = pq.read_schema(f)
    cols = [c for c in s.names if c.startswith("/") and "Timestamp" not in c]
    t = pq.read_table(f, columns=cols).slice(0, 30000).to_pandas()
    keep = []
    for c in cols:
        x = t[c].dropna()
        if len(x) < 100:
            continue
        if pd.to_numeric(x, errors="coerce").notna().mean() >= 0.95:
            keep.append(c)
    return keep


def grids(f, cols):
    t = pq.read_table(f, columns=["ts_epoch_ms"] + cols).to_pandas()
    ts = pd.to_datetime(t.pop("ts_epoch_ms"), unit="ms").dt.floor("min")
    X = t.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    X = X.where(~((X <= -9990) | np.isclose(X, 3276.7)))      # fill codes incl. -10000
    X.index = ts
    X = X.sort_index()
    g = X.groupby(level=0)
    return g.mean(), g.first()


def build(root, v, cols, mlist):
    mean, snap = [], []
    for ym in mlist:
        f = month_file(root, v, ym)
        if f is None:
            continue
        a, b = grids(f, cols); mean.append(a); snap.append(b)
        print(f"   {v} {ym}: {len(a)} min", flush=True)
    M = pd.concat(mean); S = pd.concat(snap)
    M = M[~M.index.duplicated()].asfreq("min"); S = S[~S.index.duplicated()].reindex(M.index)
    return M, S


def ends_in(grid, start, stop, n, rng):
    obs = grid.notna().any(axis=1).to_numpy().astype(np.int32)
    cov = np.convolve(obs, np.ones(L, np.int32), "full")[:len(obs)] / L
    idx = grid.index
    cand = np.where((cov >= 0.9) & (idx >= pd.Timestamp(start) + pd.Timedelta(minutes=L - 1)) & (idx < pd.Timestamp(stop)))[0] + 1
    return np.sort(rng.choice(cand, min(n, len(cand)), replace=False)) if len(cand) else np.zeros(0, int)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[3:])
    C = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))["U10"]
    mpath = out / "manifest.json"
    man = json.loads(mpath.read_text()) if mpath.exists() else {"L": L, "source": "raw-export", "vessels": {}}
    for fleet, F in FLEETS.items():
        for v in F["vessels"]:
            rv = np.random.default_rng([int(C["window_seed"]), sum(map(ord, v))])   # per-vessel stream
            if only and v not in only:
                continue
            t0 = time.time()
            em = months(*F["eval"])
            cols = numeric_columns(month_file(root, v, em[0]))
            print(f"{v}: {len(cols)} numeric tags", flush=True)
            M, S = build(root, v, cols, em)
            e = ends_in(M, F["eval"][0], F["eval"][1], int(C["eval_windows_per_vessel"]), rv)
            Wm = np.stack([M.iloc[k - L:k].to_numpy(np.float32).T for k in e])
            Ws = np.stack([S.iloc[k - L:k].to_numpy(np.float32).T for k in e])
            ok = np.isfinite(Wm).mean(2) >= 0.95
            with np.errstate(all="ignore"):
                var = np.nanstd(Wm, 2) > 1e-9
            keep = (ok & var).mean(0) >= 0.5
            np.save(out / f"{v}.npy", Wm[:, keep]); np.save(out / f"{v}_snap.npy", Ws[:, keep])
            chans = [c for c, k in zip(cols, keep) if k]
            eval_ends = [str(M.index[k - 1]) for k in e]
            del M, S
            Mt, _ = build(root, v, chans, F["train_months"])
            et = ends_in(Mt, Mt.index[0], Mt.index[-1] + pd.Timedelta(minutes=1), int(C["train_windows_per_vessel"]), rv)
            Wt = np.stack([Mt.iloc[k - L:k].to_numpy(np.float32).T for k in et])
            np.save(out / f"{v}_train.npy", Wt)
            man["vessels"][v] = {"fleet": fleet, "channels": chans, "eval_period": F["eval"],
                                 "window_ends": eval_ends, "train_months": F["train_months"],
                                 "train_window_ends": [str(Mt.index[k - 1]) for k in et]}
            print(f"{v}: {len(e)} eval windows, {len(et)} train windows, {len(chans)} channels "
                  f"({time.time() - t0:.0f}s)", flush=True)
            mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
