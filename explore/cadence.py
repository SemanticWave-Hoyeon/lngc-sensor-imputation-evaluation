"""Sampling-cadence diagnostics of the evaluation windows (1-min grid): per vessel, how often a
channel's value actually changes from one minute to the next, the typical run length of repeated
values (sample-and-hold), and the native timestamp spacing of the raw source.

    python -m explore.cadence <window dir> [raw dir for timestamps]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d = Path(sys.argv[1]); man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
SUF = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else ""     # M8: _snap arrays
rows = []
for v, info in man["vessels"].items():
    if not info["channels"] or not (d / f"{v}{SUF}.npy").exists():
        continue
    W = np.load(d / f"{v}{SUF}.npy", mmap_mode="r")[:150]
    W = np.asarray(W, np.float32)
    fin = np.isfinite(W)
    both = fin[:, :, 1:] & fin[:, :, :-1]
    with np.errstate(invalid="ignore"):
        chg = (np.abs(np.diff(W, axis=2)) > 0) & both
    ok = (fin.mean(2) >= 0.95) & (np.nanstd(W, 2) > 1e-9)               # channels the evaluation uses
    frac = chg.sum(2) / np.maximum(both.sum(2), 1)                       # share of minutes with a change
    f = frac[ok]
    rows.append({"vessel": v, "series": int(ok.sum()), "chg_median": np.median(f),
                 "chg_p10": np.quantile(f, .1), "chg_p90": np.quantile(f, .9),
                 "hold_run_median_min": np.median(1 / np.maximum(f, 1e-3)),
                 "share_series_chg<0.2": (f < 0.2).mean(), "share_series_chg>0.9": (f > 0.9).mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
if len(sys.argv) > 2 and sys.argv[2] != "--suffix":
    raw = Path(sys.argv[2])
    for f in sorted(raw.glob("*.parquet"))[:12]:
        df = pd.read_parquet(f, columns=None)
        tcol = next((c for c in df.columns if "Timestamp" in c or c in ("time", "timestamp")), df.columns[0])
        ts = pd.to_datetime(df[tcol], errors="coerce", utc=True).dropna().sort_values()
        dt = ts.diff().dt.total_seconds().dropna()
        print(f.name, "rows", len(ts), "dt median s", dt.median(), "p10", dt.quantile(.1), "p90", dt.quantile(.9))
