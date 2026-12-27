"""R08 M1: re-analysis of real gaps on the full minute timeline (structure only, no values used).

For every vessel, minutes from the first to the last recorded minute are classed as
  valid      : SOG has a valid value (not NaN, > -9990)
  invalid    : rows exist but SOG is missing or a fill code
  no_rows    : no record in the minute
A gap is a run of non-valid minutes. Runs longer than 30 days are classed as 'no data delivered'.
For gap minutes with rows, the share of key tags (shaft/ME power, GE power, ME fuel flow) that are
also non-valid is recorded, to test the whole-logger assumption.

    python explore/real_gaps2.py <raw export dir> <out dir>

Vessels and fleets come from the fleet configuration (configs/fleets.yaml, see shipdata_windows.load_fleets).
"""
import glob, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, yaml

root, out = sys.argv[1], sys.argv[2]
SOG = "/Navigation/GPS1/Sog"
KEY = re.compile(r"/Engine/MainEngine\d?/Shaft/Power$|/Engine/MainEngine\d?/Power$|/Engine/GeneratorEngine\d/Power$|"
                 r"/Engine/MainEngine\d?/Fuel(Gas|Oil)/Flow/MassFlow$")
_C = Path(__file__).resolve().parents[1] / "configs"
_F = Path(os.environ.get("FLEETS_CONFIG") or (_C / "fleets.yaml" if (_C / "fleets.yaml").exists() else _C / "fleets.example.yaml"))
FLEET = {v: fl for fl, F in yaml.safe_load(_F.read_text(encoding="utf-8"))["fleets"].items() for v in F["vessels"]}   # vessel -> fleet key


def valid(s):
    x = pd.to_numeric(s, errors="coerce")
    return x.notna() & (x > -9990)


res, runs_out = {}, {}
for v, fl in FLEET.items():
    sog_m, key_m = [], []
    for f in sorted(glob.glob(f"{root}/{v}/*/*/*.parquet")):
        names = pq.read_schema(f).names
        keys = [n for n in names if KEY.search(n)]
        cols = ["ts_epoch_ms"] + ([SOG] if SOG in names else []) + keys
        t = pq.read_table(f, columns=cols).to_pandas()
        m = pd.to_datetime(t["ts_epoch_ms"], unit="ms").dt.floor("min")
        ok = valid(t[SOG]) if SOG in t else pd.Series(False, index=t.index)
        sog_m.append(ok.groupby(m).any())
        if keys:
            kv = pd.DataFrame({k: valid(t[k]) for k in keys}).groupby(m).any()
            key_m.append(kv.mean(1))  # share of key tags valid in the minute
        else:
            key_m.append(pd.Series(np.nan, index=sog_m[-1].index))
    S = pd.concat(sog_m); S = S[~S.index.duplicated()].sort_index()
    K = pd.concat(key_m); K = K[~K.index.duplicated()].sort_index()
    full = pd.date_range(S.index[0], S.index[-1], freq="min")
    has_rows = pd.Series(full.isin(S.index), index=full)
    ok = S.reindex(full, fill_value=False)
    kv = K.reindex(full)
    a = ok.to_numpy(); starts = np.flatnonzero(~a & np.r_[True, a[:-1]]); ends = np.flatnonzero(~a & np.r_[a[1:], True])
    rows = []
    hr = has_rows.to_numpy(); kk = kv.to_numpy()
    for s0, e0 in zip(starts, ends):
        L = e0 - s0 + 1; seg_r = hr[s0:e0 + 1]; seg_k = kk[s0:e0 + 1]
        rows.append({"vessel": v, "fleet": fl, "start": str(full[s0]), "len": int(L),
                     "rows_share": float(seg_r.mean()),
                     "key_valid_share": float(np.nanmean(seg_k[seg_r])) if seg_r.any() and np.isfinite(seg_k[seg_r]).any() else np.nan})
    runs_out[v] = rows
    print(v, fl, "minutes", len(full), "gaps", len(rows), flush=True)
df = pd.DataFrame([r for v in runs_out for r in runs_out[v]])
df.to_csv(f"{out}/real_gaps2_runs.csv", index=False)
