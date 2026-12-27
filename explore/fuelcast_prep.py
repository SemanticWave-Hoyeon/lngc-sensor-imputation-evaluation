"""U7: FuelCast (public, 3 ships, 5-min) -> window arrays in the layout impute_u3 expects.

Per ship: numeric columns except `index` and all-NaN columns; temporal split at 70% of the
record: training windows (random 512-step crops) from the first 70%, evaluation windows (random
512-step windows) from the last 30%. One step = 5 min.

    python explore/fuelcast_prep.py <raw dir> <out dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

L = 512
raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
C = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))["U7"]
rng = np.random.default_rng(int(C["window_seed"]))
man = {"L": L, "step_minutes": 5, "vessels": {}}
for v in C["vessels"]:
    d = pd.read_parquet(raw / f"{v}.parquet").sort_values("index")
    num = d.select_dtypes("number").drop(columns=["index"])
    num = num.loc[:, num.notna().any()]
    X = num.to_numpy(np.float32).T                                   # (C, T)
    T = X.shape[1]; cut = int(T * C["train_fraction"])
    tr_end = rng.integers(L, cut + 1, int(C["train_windows_per_vessel"]))
    ev_end = rng.integers(cut + L, T + 1, int(C["eval_windows_per_vessel"]))
    np.save(out / f"{v}_train.npy", np.stack([X[:, e - L:e] for e in tr_end]))
    np.save(out / f"{v}.npy", np.stack([X[:, e - L:e] for e in ev_end]))
    man["vessels"][v] = {"channels": list(num.columns), "window_ends": [int(e) for e in ev_end],
                         "train_window_ends": [int(e) for e in tr_end], "split_index": cut, "steps": T}
    print(v, "channels", num.shape[1], "steps", T, "split", cut, flush=True)
(out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
