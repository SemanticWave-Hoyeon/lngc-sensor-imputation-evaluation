"""U2-C and related window sets: 512-minute windows for the confirmatory imputation replications
(fleet Gamma by default; fleet Alpha and the 10-s raw export through the flags below).

Per vessel: `windows_per_vessel` random window ends (protocol addendum U2C), 1-minute grid,
native units, sentinels -> NaN. The stored channel set per vessel = numeric tags that pass the
U2C channel rule (>= 95% observed and not constant) in at least half of the windows; the rule
is applied again per window at evaluation time.

    python explore/fleet_windows.py --src <raw export dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

L = 512


def load_cfg():
    here = Path(__file__).resolve().parent
    return yaml.safe_load((here / "protocol_addendum.yaml").read_text(encoding="utf-8"))["U2C"]


def raw10s_main(src: Path, out: Path) -> None:
    """U2D confirmation set: 10-s raw export (strings), windows from the U2D period,
    resampled to 1-minute means. Sentinels (-9990..-9999) and the int16 placeholder
    3276.7 -> NaN."""
    D = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))["U2D"]
    rng = np.random.default_rng(int(D["seed"]))
    lo, hi = pd.Timestamp(D["raw10s_period"][0]), pd.Timestamp(D["raw10s_period"][1]) + pd.Timedelta(days=1)
    man = {"L": L, "source": "raw-10s", "vessels": {}}
    for v in D["raw10s_vessels"]:
        import pyarrow.parquet as pq
        files = [f for f in sorted((src / v).glob("*/*/*.parquet"))
                 if lo <= pd.Timestamp(f"{f.parent.parent.name}-{f.parent.name}-01") < hi
                 and len(pq.ParquetFile(f).schema_arrow.names) > 2]          # skip timestamp-only stub files
        sizes = np.array([max(f.stat().st_size, 1) for f in files], float)
        n = int(D["windows_per_vessel"])
        pick = rng.choice(len(files), n, p=sizes / sizes.sum())
        wins, ends, cols_ref = [], [], None
        for fi in np.unique(pick):
            df = pd.read_parquet(files[fi])
            tms = df["ts_epoch_ms"].to_numpy()
            cols = [c for c in df.columns if c not in ("ts_utc", "ts_epoch_ms") and not c.startswith("TestTag_")]
            if cols_ref is None:
                cols_ref = cols
            df = df.reindex(columns=["ts_utc", "ts_epoch_ms"] + cols_ref)        # month-to-month schema drift
            minute = (tms // 60000) * 60000
            m0, m1 = int(minute.min()), int(minute.max())
            for _ in range(int((pick == fi).sum())):
                e = int(rng.integers(m0 + L * 60000, m1 + 60000)) // 60000 * 60000
                sel = (minute > e - L * 60000) & (minute <= e)
                sub = df.loc[sel, cols_ref].apply(pd.to_numeric, errors="coerce")
                sub = sub.where(~(((sub <= -9990) & (sub >= -9999.5)) | np.isclose(sub, 3276.7)))
                sub.index = pd.to_datetime(minute[sel], unit="ms")
                g = sub.groupby(level=0).mean().reindex(pd.date_range(end=pd.to_datetime(e, unit="ms"), periods=L, freq="min"))
                wins.append(g.to_numpy(np.float32).T); ends.append(str(pd.to_datetime(e, unit="ms")))
            print(f"  {v} {files[fi].name}: {int((pick == fi).sum())} windows", flush=True)
        W = np.stack(wins)
        obs = np.isfinite(W).mean(2) >= 0.95
        with np.errstate(all="ignore"):
            var = np.nanstd(W, 2) > 1e-9
        keep = (obs & var).mean(0) >= 0.5
        np.save(out / f"{v}.npy", W[:, keep])
        man["vessels"][v] = {"channels": [c for c, k in zip(cols_ref, keep) if k], "window_ends": ends}
        print(f"{v}: {len(wins)} windows, {int(keep.sum())} channels", flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def alpha_main(src: Path, out: Path) -> None:
    """U2F confirmation set: raw fleet-Alpha export (ISO 19848 tags), 1-minute means."""
    F = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))["U2F"]
    rng = np.random.default_rng(int(F["seed"]))
    end_before = pd.Timestamp(F["end_before"])
    man = {"L": L, "source": "Alpha", "vessels": {}}
    for v in F["vessels"]:
        df = pd.read_parquet(src / f"{v}.parquet")
        ts = pd.to_datetime(df["/Timestamp/UTC"], errors="coerce")
        cols = [c for c in df.columns if c.startswith("/") and c != "/Timestamp/UTC"]
        num = df[cols].apply(pd.to_numeric, errors="coerce")
        num = num.where((num > -9990) | (num < -9999.5))
        num.index = ts.dt.floor("min")
        num = num[(~num.index.isna()) & (num.index < end_before)]
        grid = num.groupby(level=0).mean().sort_index().asfreq("min")
        # window ends only where >= 90% of the 512 minutes carry any observation (the grid
        # spans long recording gaps; uniform ends gave mostly empty windows)
        any_obs = grid.notna().any(axis=1).to_numpy().astype(np.int32)
        cov = np.convolve(any_obs, np.ones(L, np.int32), "full")[:len(any_obs)] / L
        cand = np.where(cov >= 0.9)[0] + 1                                     # end index (exclusive)
        cand = cand[cand >= L]
        ends = rng.choice(cand, min(int(F["windows_per_vessel"]), len(cand)), replace=False)
        W = np.stack([grid.iloc[e - L:e].to_numpy(np.float32).T for e in ends])
        obs = np.isfinite(W).mean(2) >= 0.95
        with np.errstate(all="ignore"):
            var = np.nanstd(W, 2) > 1e-9
        keep = (obs & var).mean(0) >= 0.5
        np.save(out / f"{v}.npy", W[:, keep])
        man["vessels"][v] = {"channels": [c for c, k in zip(cols, keep) if k],
                             "window_ends": [str(grid.index[e - 1]) for e in ends]}
        print(f"{v}: {len(ends)} windows, {int(keep.sum())} channels", flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def alpha_fresh_main(src: Path, out: Path, eval_dir: Path) -> None:
    """U9: fresh Alpha evaluation windows on the U2F channel set; window ends >= L minutes from every
    U2F evaluation window end (no shared minute); same coverage rule and end_before as U2F."""
    F = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))
    U, N = F["U2F"], F["U9"]
    rng = np.random.default_rng(int(N["window_seed"]))
    man_e = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    end_before = pd.Timestamp(U["end_before"])
    man = {"L": L, "source": "Alpha", "vessels": {}}
    for v, info in man_e["vessels"].items():
        if not info["channels"]:
            continue
        df = pd.read_parquet(src / f"{v}.parquet")
        ts = pd.to_datetime(df["/Timestamp/UTC"], errors="coerce")
        num = df[info["channels"]].apply(pd.to_numeric, errors="coerce")
        num = num.where((num > -9990) | (num < -9999.5))
        num.index = ts.dt.floor("min")
        num = num[(~num.index.isna()) & (num.index < end_before)]
        grid = num.groupby(level=0).mean().sort_index().asfreq("min")
        any_obs = grid.notna().any(axis=1).to_numpy().astype(np.int32)
        cov = np.convolve(any_obs, np.ones(L, np.int32), "full")[:len(any_obs)] / L
        cand = np.where(cov >= 0.9)[0] + 1
        cand = cand[cand >= L]
        ev_end = pd.to_datetime(info["window_ends"]).values.astype("datetime64[m]").astype(np.int64)
        c_end = grid.index[cand - 1].values.astype("datetime64[m]").astype(np.int64)
        cand = cand[np.abs(c_end[:, None] - ev_end[None, :]).min(1) >= L]
        if len(cand) == 0:
            print(f"{v}: no fresh candidate window - vessel skipped", flush=True)
            continue
        ends = rng.choice(cand, min(int(N["windows_per_vessel"]), len(cand)), replace=False)
        W = np.stack([grid.iloc[e - L:e].to_numpy(np.float32).T for e in ends])
        np.save(out / f"{v}.npy", W)
        man["vessels"][v] = {"channels": info["channels"], "window_ends": [str(grid.index[e - 1]) for e in ends],
                             "candidates": int(len(cand))}
        print(f"{v}: {len(ends)} fresh windows from {len(cand)} candidates", flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def alpha_train_main(src: Path, out: Path, eval_dir: Path) -> None:
    """U2H: per-vessel TRAINING windows for in-domain imputers, on the evaluation channel set,
    with no minute overlapping any U2F evaluation window."""
    F = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))
    H, U = F["U2H"], F["U2F"]
    rng = np.random.default_rng(int(H["seed"]))
    man_e = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    end_before = pd.Timestamp(U["end_before"])
    for v, info in man_e["vessels"].items():
        if not info["channels"]:
            continue
        df = pd.read_parquet(src / f"{v}.parquet")
        ts = pd.to_datetime(df["/Timestamp/UTC"], errors="coerce")
        num = df[info["channels"]].apply(pd.to_numeric, errors="coerce")
        num = num.where((num > -9990) | (num < -9999.5))
        num.index = ts.dt.floor("min")
        num = num[(~num.index.isna()) & (num.index < end_before)]
        grid = num.groupby(level=0).mean().sort_index().asfreq("min")
        any_obs = grid.notna().any(axis=1).to_numpy().astype(np.int32)
        cov = np.convolve(any_obs, np.ones(L, np.int32), "full")[:len(any_obs)] / L
        cand = np.where(cov >= 0.9)[0] + 1
        cand = cand[cand >= L]
        ev_end = pd.to_datetime(info["window_ends"]).values.astype("datetime64[m]").astype(np.int64)
        c_end = grid.index[cand - 1].values.astype("datetime64[m]").astype(np.int64)
        far = np.abs(c_end[:, None] - ev_end[None, :]).min(1) >= 2 * L                # no overlap with eval windows
        cand = cand[far]
        if len(cand) < 100:                                    # too little non-overlapping data
            print(f"{v}: only {len(cand)} candidate training windows - vessel skipped", flush=True)
            continue
        ends = rng.choice(cand, min(int(H["train_windows_per_vessel"]), len(cand)), replace=False)
        W = np.stack([grid.iloc[e - L:e].to_numpy(np.float32).T for e in ends])
        np.save(out / f"{v}_train.npy", W)
        print(f"{v}: {len(ends)} training windows, {W.shape[1]} channels", flush=True)


def gamma_train_main(src: Path, out: Path, eval_dir: Path, avoid_dirs) -> None:
    """U4: fleet-Gamma TRAINING windows on the U2I evaluation channel set, >= 2 x L minutes away from
    every U2C and U2I window end; windows with < 50% observed values are redrawn."""
    U = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))["U4"]
    rng = np.random.default_rng(int(U["window_seed"]))
    man_e = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    avoid = {}
    for d in avoid_dirs:
        for v, i in json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))["vessels"].items():
            e = pd.to_datetime(i["window_ends"]).values.astype("datetime64[m]").astype(np.int64)
            avoid[v] = np.concatenate([avoid.get(v, np.zeros(0, np.int64)), e])
    man_t = {"L": L, "vessels": {}}
    for v, info in man_e["vessels"].items():
        cols = info["channels"]
        files = sorted(src.glob(f"{v}_*.parquet"))
        sizes = np.array([max(f.stat().st_size, 1) for f in files], float)
        n = int(U["train_windows_per_vessel"])
        pick = rng.choice(len(files), n, p=sizes / sizes.sum())
        wins, tends = [], []
        for fi in np.unique(pick):
            df = pd.read_parquet(files[fi])
            ts = pd.to_datetime(df["timestamp"] if "timestamp" in df else df.iloc[:, 0], utc=True, errors="coerce")
            num = df.reindex(columns=cols).apply(pd.to_numeric, errors="coerce")
            num = num.where((num > -9990) | (num < -9999.5))
            num.index = ts.dt.tz_convert(None).dt.floor("min")
            num = num[~num.index.isna()].groupby(level=0).mean().sort_index()
            grid = num.asfreq("min")
            if len(grid) <= L:
                continue
            gm = grid.index.values.astype("datetime64[m]").astype(np.int64)
            for _ in range(int((pick == fi).sum())):
                for _try in range(200):
                    e = int(rng.integers(L, len(grid)))
                    far = np.abs(avoid[v] - gm[e - 1]).min() >= 2 * L
                    w = grid.iloc[e - L:e].to_numpy(np.float32).T
                    if far and np.isfinite(w).mean() >= 0.5:
                        wins.append(w); tends.append(str(grid.index[e - 1])); break
        W = np.stack(wins)
        np.save(out / f"{v}_train.npy", W)
        man_t["vessels"][v] = {"channels": cols, "window_ends": tends}
        print(f"{v}: {len(W)} training windows, {W.shape[1]} channels", flush=True)
    (out / "train_manifest.json").write_text(json.dumps(man_t, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw10s", action="store_true")
    ap.add_argument("--alpha", action="store_true")
    ap.add_argument("--alpha_train", action="store_true")
    ap.add_argument("--fresh_from", default=None, help="U2I: earlier window set to avoid")
    ap.add_argument("--eval_dir", default=None)
    ap.add_argument("--gamma_train", action="store_true")
    ap.add_argument("--u5", action="store_true")
    ap.add_argument("--alpha_fresh", action="store_true")
    ap.add_argument("--avoid", nargs="*", default=[])
    a = ap.parse_args()
    if a.alpha_fresh:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        return alpha_fresh_main(Path(a.src), Path(a.out), Path(a.eval_dir))
    if a.gamma_train:
        return gamma_train_main(Path(a.src), Path(a.out), Path(a.eval_dir), a.avoid)
    if a.alpha_train:
        return alpha_train_main(Path(a.src), Path(a.out), Path(a.eval_dir))
    if a.alpha:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        return alpha_main(Path(a.src), Path(a.out))
    if a.raw10s:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        return raw10s_main(Path(a.src), Path(a.out))
    C = load_cfg()
    src, out = Path(a.src), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(C["seed"]))
    avoid = {}
    if a.u5:                                           # U5: new windows away from U2C, U2I and U4-train
        rng = np.random.default_rng(int(yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml")
                                                       .read_text(encoding="utf-8"))["U5"]["window_seed"]))
        for dd in a.avoid:
            mf = Path(dd) / ("train_manifest.json" if (Path(dd) / "train_manifest.json").exists() else "manifest.json")
            for v, i in json.loads(mf.read_text(encoding="utf-8"))["vessels"].items():
                e = pd.to_datetime(i["window_ends"]).values.astype("datetime64[m]").astype(np.int64)
                avoid[v] = np.concatenate([avoid.get(v, np.zeros(0, np.int64)), e])
    elif a.fresh_from:                                   # U2I: new windows away from the U2C windows
        I = yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml").read_text(encoding="utf-8"))["U2I"]
        rng = np.random.default_rng(int(I["seed"]))
        old = json.loads((Path(a.fresh_from) / "manifest.json").read_text(encoding="utf-8"))
        avoid = {v: pd.to_datetime(i["window_ends"]).values.astype("datetime64[m]").astype(np.int64)
                 for v, i in old["vessels"].items()}
    man = {"L": L, "vessels": {}}
    sep = 2
    if a.u5:
        sep = float(yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml")
                                   .read_text(encoding="utf-8"))["U5"]["min_separation_windows"])
        u2i_cols = {v: i["channels"] for v, i in json.loads((Path(a.eval_dir) / "manifest.json")
                                                             .read_text(encoding="utf-8"))["vessels"].items()}
        C = dict(C, windows_per_vessel=yaml.safe_load((Path(__file__).resolve().parent / "protocol_addendum.yaml")
                                                      .read_text(encoding="utf-8"))["U5"]["windows_per_vessel"])
    for v in C["vessels"]:
        files = sorted(src.glob(f"{v}_*.parquet"))
        sizes = np.array([max(f.stat().st_size, 1) for f in files], float)
        n = int(C["windows_per_vessel"])
        pick = rng.choice(len(files), n, p=sizes / sizes.sum())
        wins, ends = [], []
        cols_ref = None
        for fi in np.unique(pick):
            df = pd.read_parquet(files[fi])
            ts = pd.to_datetime(df["timestamp"] if "timestamp" in df else df.iloc[:, 0], utc=True, errors="coerce")
            num = df.select_dtypes("number")
            num = num.where((num > -9990) | (num < -9999.5))             # sentinels -9990..-9999 -> NaN
            num.index = ts.dt.tz_convert(None).dt.floor("min")
            num = num[~num.index.isna()]
            num = num.groupby(level=0).mean().sort_index()
            if cols_ref is None:
                cols_ref = u2i_cols[v] if a.u5 else list(num.columns)
            num = num.reindex(columns=cols_ref)
            grid = num.asfreq("min")
            if len(grid) <= L:
                continue
            gm = grid.index.values.astype("datetime64[m]").astype(np.int64)
            for _ in range(int((pick == fi).sum())):
                for _try in range(200):
                    e = int(rng.integers(L, len(grid)))
                    if v not in avoid or np.abs(avoid[v] - gm[e - 1]).min() >= sep * L:
                        break
                else:
                    if a.u5:                                   # U5: never keep a window that breaks the rule
                        continue
                w = grid.iloc[e - L:e].to_numpy(np.float32).T                 # (C, L)
                wins.append(w); ends.append(str(grid.index[e - 1]))
            print(f"  {v} {files[fi].name}: {int((pick == fi).sum())} windows", flush=True)
        W = np.stack(wins)                                                     # (n, C, L)
        obs = np.isfinite(W).mean(2) >= 0.95
        with np.errstate(all="ignore"):
            var = np.nanstd(W, 2) > 1e-9
        keep = (obs & var).mean(0) >= 0.5
        if a.u5:                                               # U5: same channel set as U2I / U4 training
            keep = np.ones(len(cols_ref), bool)
        np.save(out / f"{v}.npy", W[:, keep])
        man["vessels"][v] = {"channels": [c for c, k in zip(cols_ref, keep) if k], "window_ends": ends}
        print(f"{v}: {len(wins)} windows, {int(keep.sum())} channels", flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
