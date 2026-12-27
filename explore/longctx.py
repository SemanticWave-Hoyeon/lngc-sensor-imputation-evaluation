"""P1 long-context pilot (protocol `P1`).

Label-free patch encoder over a 6 h context (1-min grid, 10-min patches). Each token is one
(variable, patch); attention alternates along time (within a variable) and across variables
(within a patch). Missing values and blocked channels enter as the mask token, so the same
encoder serves every source-blind input set.

    python -m explore.longctx pretrain
    python -m explore.longctx eval --task T3|VS|LD
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .common import active_channels, finish, fold_dir, protocol, read_json, run_dir, write_json
from lngc_ssl.data import schema as sch
from lngc_ssl.data.normalizer import load_scaler

PT_NAME = "lc__pretrain"
_P1 = None                                   # smoke-test override of protocol P1


def cfg() -> Dict:
    return _P1 if _P1 is not None else protocol()["P1"]


# --------------------------------------------------------------------- data
class Grid:
    """Per-vessel full 1-minute grids of the time fold (NaN where the fold dropped a row),
    scaled exactly like FoldData (train-only robust scaler, clip ±10)."""

    def __init__(self, extra: bool = False):
        P = protocol()
        d = fold_dir("time")
        clip = float(P["data"]["clip_abs_after_scaling"])
        scaler = load_scaler(d / "scaler.npz")
        self.x: Dict[int, np.ndarray] = {}
        self.ok: Dict[int, np.ndarray] = {}
        self.t0: Dict[int, int] = {}
        self.frames: Dict[int, pd.DataFrame] = {}
        for v in P["data"]["vessels"]:
            df = pd.read_parquet(d / f"{v}.parquet")
            df.index = pd.DatetimeIndex(df.index)
            m = df.index.values.astype("datetime64[m]").astype(np.int64)
            t0 = int(m.min()); n = int(m.max()) - t0 + 1
            raw = df[list(sch.NUMERIC_55)].to_numpy(np.float32)
            ok = np.isfinite(raw)
            xn = (raw - scaler.median.astype(np.float32)) / scaler.scale.astype(np.float32)
            np.clip(xn, -clip, clip, out=xn); xn[~ok] = 0.0
            X = np.zeros((n, len(sch.NUMERIC_55)), np.float32); O = np.zeros_like(X, dtype=bool)
            X[m - t0] = xn; O[m - t0] = ok
            vid = sch.VESSEL_TO_ID[v]
            self.x[vid], self.ok[vid], self.t0[vid] = X, O, t0
            self.frames[vid] = df
        self.extra_ids = []
        if extra:                                            # P2: unlabeled Alpha vessels (ids 100+)
            from .common import OUT_ROOT
            for i, v in enumerate(P["P2"]["alpha_vessels"]):
                df = pd.read_parquet(OUT_ROOT / "alpha" / f"{v}.parquet")
                df.index = pd.DatetimeIndex(df.index)
                m = df.index.values.astype("datetime64[m]").astype(np.int64)
                t0 = int(m.min()); n = int(m.max()) - t0 + 1
                raw = df[list(sch.NUMERIC_55)].to_numpy(np.float32)
                ok = np.isfinite(raw)
                xn = (raw - scaler.median.astype(np.float32)) / scaler.scale.astype(np.float32)
                np.clip(xn, -clip, clip, out=xn); xn[~ok] = 0.0
                X = np.zeros((n, len(sch.NUMERIC_55)), np.float32); O = np.zeros_like(X, dtype=bool)
                X[m - t0] = xn; O[m - t0] = ok
                vid = 100 + i
                self.x[vid], self.ok[vid], self.t0[vid] = X, O, t0
                self.frames[vid] = df
                self.extra_ids.append(vid)

    def windows(self, vids: np.ndarray, end_min: np.ndarray, cols: np.ndarray, L: int):
        """x (N,D,L) float32 and miss (N,D,L) bool for windows ending at (and including) end_min."""
        N, D = len(vids), len(cols)
        x = np.zeros((N, D, L), np.float32); miss = np.ones((N, D, L), bool)
        ar = np.arange(L) - (L - 1)
        for vid in np.unique(vids):
            sel = np.where(vids == vid)[0]
            idx = end_min[sel][:, None] - self.t0[int(vid)] + ar[None, :]          # (n,L)
            inside = (idx >= 0) & (idx < len(self.x[int(vid)]))
            idc = np.clip(idx, 0, len(self.x[int(vid)]) - 1)
            xv = self.x[int(vid)][idc][:, :, cols]                                 # (n,L,D)
            ov = self.ok[int(vid)][idc][:, :, cols] & inside[:, :, None]
            x[sel] = np.where(ov, xv, 0.0).transpose(0, 2, 1)
            miss[sel] = (~ov).transpose(0, 2, 1)
        return x, miss


def anchor_minutes(A: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(A["ts_last"]).values.astype("datetime64[m]").astype(np.int64)


# -------------------------------------------------------------------- model
class PatchEncoder(nn.Module):
    def __init__(self, n_sensors: int, P: int, NP: int, d: int, depth: int, heads: int, ff_mult: int,
                 dropout: float):
        super().__init__()
        self.P, self.NP, self.d = P, NP, d
        self.inp = nn.Linear(2 * P, d)
        self.var_emb = nn.Embedding(n_sensors, d)
        self.pos = nn.Parameter(torch.zeros(NP, d)); nn.init.normal_(self.pos, std=0.02)
        self.mask_tok = nn.Parameter(torch.zeros(d)); nn.init.normal_(self.mask_tok, std=0.02)

        def layer():
            return nn.TransformerEncoderLayer(d, heads, ff_mult * d, dropout, batch_first=True, norm_first=True,
                                              activation="gelu")
        self.time_layers = nn.ModuleList([layer() for _ in range(depth)])
        self.var_layers = nn.ModuleList([layer() for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, P)

    def encode(self, x, miss, sids, token_mask=None):
        """x, miss (B,D,L); sids (D,) long; token_mask (B,D,NP) bool = SSL-masked tokens."""
        B, D, L = x.shape
        xp = x.view(B, D, self.NP, self.P); mp = miss.view(B, D, self.NP, self.P).float()
        h = self.inp(torch.cat([xp * (1 - mp), mp], -1))
        h = h + self.var_emb(sids)[None, :, None, :] + self.pos[None, None]
        empty = mp.mean(-1) >= 1.0                                   # inherited: nothing observed
        hide = empty if token_mask is None else (empty | token_mask)
        mt = self.mask_tok + self.var_emb(sids)[None, :, None, :] + self.pos[None, None]
        h = torch.where(hide[..., None], mt.expand_as(h), h)
        for tl, vl in zip(self.time_layers, self.var_layers):
            h = tl(h.reshape(B * D, self.NP, self.d)).view(B, D, self.NP, self.d)
            h = vl(h.permute(0, 2, 1, 3).reshape(B * self.NP, D, self.d)).view(B, self.NP, D, self.d)
            h = h.permute(0, 2, 1, 3)
        return self.norm(h)                                          # (B,D,NP,d)

    def forward(self, x, miss, sids, token_mask):
        h = self.encode(x, miss, sids, token_mask)
        return self.head(h)                                          # (B,D,NP,P)

    @torch.no_grad()
    def embed(self, x, miss, sids):
        h = self.encode(x, miss, sids)
        return torch.cat([h.mean((1, 2)), h[:, :, -6:].mean((1, 2))], -1)   # 2d: whole 6 h + last hour


def build_model() -> PatchEncoder:
    C = cfg(); M = C["model"]
    NP = int(C["context_min"]) // int(C["patch_min"])
    return PatchEncoder(len(sch.NUMERIC_55), int(C["patch_min"]), NP, int(M["d"]), int(M["depth"]),
                        int(M["heads"]), int(M["ff_mult"]), float(M["dropout"]))


def make_token_mask(B: int, D: int, NP: int, mk: Dict, rng: np.random.Generator) -> np.ndarray:
    m = rng.random((B, D, NP)) < float(mk["p_token"])
    ch = rng.random((B, D)) < float(mk["p_channel"])
    m |= ch[:, :, None]
    for b in range(B):
        if rng.random() < float(mk["p_time_block"]):
            w = int(mk["time_block_patches"]); s = int(rng.integers(0, NP - w + 1))
            m[b, :, s:s + w] = True
        if rng.random() < float(mk["p_future"]):
            m[b, :, NP - int(mk["future_patches"]):] = True
    return m


# ----------------------------------------------------------------- pretrain
VARIANTS = {"p1": {"pt": "lc__pretrain", "eval": "lc__eval", "extra": False},
            "p2a": {"pt": "lc2a__pretrain", "eval": "lc2a__eval", "extra": True}}


def pretrain(variant: str = "p1") -> None:
    t0 = time.time()
    C = cfg(); PC = C["pretrain"]; ES = PC["early_stopping"]
    VV = VARIANTS[variant]
    out = run_dir(VV["pt"]); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(PC["seed"])); torch.manual_seed(int(PC["seed"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = Grid(extra=VV["extra"])
    A = pd.read_parquet(fold_dir("time") / "anchors.parquet")
    ch = active_channels(C["variant"])
    cols = np.array([sch.SENSOR_NAME_TO_ID[c] for c in ch]); sids = torch.tensor(cols, device=dev)
    L = int(C["context_min"]); NP = L // int(C["patch_min"])
    vid_all = A["vessel_id"].to_numpy(); em_all = anchor_minutes(A); sp = A["split"].to_numpy()
    tr = np.where(sp == 0)[0][::int(PC["anchor_stride"])]
    va = np.where(sp == 1)[0]
    n_beta_ends = int(len(tr))
    if VV["extra"]:                                  # append Alpha window ends as pseudo-anchors
        st = int(protocol()["P2"]["alpha_minute_stride"])
        ev_v, ev_m = [], []
        for vid in G.extra_ids:
            m = G.frames[vid].index.values.astype("datetime64[m]").astype(np.int64)[::st]
            ev_v.append(np.full(len(m), vid)); ev_m.append(m)
        n0 = len(vid_all)
        vid_all = np.concatenate([vid_all, np.concatenate(ev_v)])
        em_all = np.concatenate([em_all, np.concatenate(ev_m)])
        tr = np.concatenate([tr, np.arange(n0, len(vid_all))])
    va = np.sort(np.random.default_rng(12345).choice(va, int(ES["val_batches"]) * int(PC["batch_size"]), replace=False))
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(PC["lr"]), weight_decay=float(PC["weight_decay"]))
    total = int(PC["max_steps"]); warm = int(PC["warmup_steps"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    mk = PC["masking"]; B = int(PC["batch_size"])
    vrng = np.random.default_rng(12345)
    vmasks = [make_token_mask(B, len(cols), NP, mk, vrng) for _ in range(int(ES["val_batches"]))]
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def batch_loss(rows, tmask):
        x, miss = G.windows(vid_all[rows], em_all[rows], cols, L)
        xt = torch.from_numpy(x).to(dev); mt = torch.from_numpy(miss).to(dev)
        tm = torch.from_numpy(tmask).to(dev)
        with torch.autocast(**amp):
            rec = model(xt, mt, sids, tm)
        tgt = xt.view(len(rows), len(cols), NP, -1); obs = ~mt.view_as(tgt)
        w = (tm[..., None] & obs).float()
        return (((rec.float() - tgt) ** 2) * w).sum() / w.sum().clamp(min=1.0)

    @torch.no_grad()
    def validate():
        model.eval(); tot = 0.0
        for i in range(int(ES["val_batches"])):
            tot += float(batch_loss(va[i * B:(i + 1) * B], vmasks[i]))
        model.train()
        return tot / int(ES["val_batches"])

    hist, best, best_step, bad, stopped = [], None, None, 0, None
    model.train()
    for step in range(1, total + 1):
        rows = rng.choice(tr, B, replace=False)
        loss = batch_loss(rows, make_token_mask(B, len(cols), NP, mk, rng))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0:
            print(f"[lc] step {step} loss {float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step % int(ES["eval_every"]) == 0:
            v = validate(); hist.append([step, v])
            if best is None or v < best * (1 - float(ES["min_rel_improvement"])):
                best, best_step, bad = v, step, 0
                torch.save({"model": model.state_dict(), "step": step, "channels": ch}, out / "encoder.pt")
            else:
                bad += 1
            print(f"[lc] val {v:.5f} best {best:.5f}@{best_step} bad {bad}", flush=True)
            write_json(out / "early_stopping.json", {"history": hist, "best": best, "best_step": best_step})
            if bad >= int(ES["patience_evals"]) and step >= int(ES["min_steps"]):
                stopped = step
                break
    n_par = sum(p.numel() for p in model.parameters())
    write_json(out / "pretrain_info.json", {"channels": ch, "n_train_ends": int(len(tr)), "params": n_par,
                                            "variant": variant, "n_beta5_ends": n_beta_ends,
                                            "best_step": best_step, "stopped_at": stopped, "best_val": best,
                                            "config": C})
    finish(out, "ok", [out / "encoder.pt", out / "pretrain_info.json"], t0=t0,
           extra={"best_step": best_step, "stopped_at": stopped, "params": n_par})


def load_encoder(dev, name: str = PT_NAME) -> Tuple[PatchEncoder, List[str]]:
    st = torch.load(run_dir(name) / "encoder.pt", map_location="cpu", weights_only=False)
    m = build_model(); m.load_state_dict(st["model"]); m.to(dev).eval()
    return m, st["channels"]


# --------------------------------------------------------------------- eval
def task_labels(task: str, A: pd.DataFrame, G: Grid) -> Tuple[np.ndarray, np.ndarray]:
    """(y, observed) aligned with anchors; the label is read at the window end."""
    T = cfg()["tasks"][task]
    if task == "T3":
        return A["y_T3"].to_numpy().astype(np.int64), A["obs_T3"].to_numpy(bool)
    y = np.full(len(A), -1, np.int64)
    vids = A["vessel_id"].to_numpy(); ts = pd.to_datetime(A["ts_last"]).to_numpy()
    for vid in np.unique(vids):
        sel = np.where(vids == vid)[0]
        f = G.frames[int(vid)].reindex(pd.DatetimeIndex(ts[sel]))
        if T["label"] == "vessel_state":
            classes = ["AtPort", "Maneuvering", "AtSea"]
            s = f["vessel_state"].astype("string").fillna("").to_numpy(dtype=object)
            y[sel] = [classes.index(c) if c in classes else -1 for c in s]
        else:
            vol = f[["tank1_volume", "tank2_volume", "tank3_volume", "tank4_volume"]].to_numpy(float)
            ok = np.isfinite(vol).all(1)
            y[sel] = np.where(ok, (vol.sum(1) > float(T["laden_threshold_m3"])).astype(np.int64), -1)
    return y, y >= 0


def summary_features(x: np.ndarray, miss: np.ndarray) -> np.ndarray:
    """Input-matched 6 h features per channel: last, mean, std, min, max, last-hour mean, slope, missing share."""
    v = np.where(miss, np.nan, x)
    last = v[:, :, -1]
    with np.errstate(all="ignore"):
        f = [np.nanmean(v, 2), np.nanstd(v, 2), np.nanmin(v, 2), np.nanmax(v, 2), np.nanmean(v[:, :, -60:], 2),
             (np.nanmean(v[:, :, -30:], 2) - np.nanmean(v[:, :, :30], 2)) / v.shape[2]]
    feats = np.concatenate([last] + f + [miss.mean(2)], 1).astype(np.float32)
    return feats


def run_eval(task: str, variant: str = "p1", only_m2: bool = False) -> None:
    from .extract import embed_arrays, encoder_path, load_encoder as load_m1
    from .metrics import vessel_metrics
    from .models import fit_linear, fit_xgb, raw_xgb_features
    t0 = time.time()
    C = cfg(); E = C["eval"]
    VV = VARIANTS[variant]
    out = run_dir(f"{VV['eval']}__{task}"); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = Grid()
    A = pd.read_parquet(fold_dir("time") / "anchors.parquet")
    y_all, obs = task_labels(task, A, G)
    sp = A["split"].to_numpy(); vid_all = A["vessel_id"].to_numpy(); em_all = anchor_minutes(A)
    ts_all = A["ts_last"].to_numpy()
    rng = np.random.default_rng(int(E["cap_seed"]))
    tr = np.where((sp == 0) & obs)[0]; ev = np.where((sp == 1) & obs)[0]
    tr = np.sort(rng.choice(tr, min(len(tr), int(E["train_cap"])), replace=False))
    ev = np.sort(rng.choice(ev, min(len(ev), int(E["eval_cap"])), replace=False))
    ch = active_channels(C["variant"]); block = set(C["tasks"][task]["block"])
    keep = [c for c in ch if c not in block]
    cols_all = np.array([sch.SENSOR_NAME_TO_ID[c] for c in ch])
    blocked = np.array([c in block for c in ch])
    L = int(C["context_min"])
    m2, m2_ch = load_encoder(dev, VV["pt"]); assert m2_ch == ch
    sids = torch.tensor(cols_all, device=dev)
    m1 = load_m1(encoder_path("E2"), dev)

    def features(rows):
        """All method inputs for `rows`, built from the same 6 h windows (blocked channels removed)."""
        Z2, Z1, S6, X10 = [], [], [], []
        for s in range(0, len(rows), 4096):
            r = rows[s:s + 4096]
            x, miss = G.windows(vid_all[r], em_all[r], cols_all, L)
            miss[:, blocked, :] = True; x[:, blocked, :] = 0.0
            # 512-window GPU batches: 4096 x (39 x 36 tokens) filled the 24 GB card and pushed
            # WDDM into shared-memory paging (very slow) when two jobs overlapped
            zs = []
            for b in range(0, len(r), 512):
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    zs.append(m2.embed(torch.from_numpy(x[b:b + 512]).to(dev),
                                       torch.from_numpy(miss[b:b + 512]).to(dev), sids).float().cpu().numpy())
            Z2.append(np.concatenate(zs))
            x10, m10 = x[:, :, -10:], miss[:, :, -10:].astype(np.uint8)
            sv = (10 - m10.sum(2)) >= int(np.ceil(protocol()["data"]["sensor_valid_ratio"] * 10))
            Z1.append(embed_arrays(m1, x10, m10, sv, ch, dev))
            kk = ~blocked
            S6.append(summary_features(x[:, kk], miss[:, kk]))
            X10.append(raw_xgb_features(x10[:, kk], m10[:, kk], sv[:, kk]))
        return {"m2": np.concatenate(Z2), "m1": np.concatenate(Z1), "s6": np.concatenate(S6),
                "x10": np.concatenate(X10)}

    # 7-day contiguous label block per vessel (secondary condition)
    bc = C["block_7d"]; b7 = []
    tr_all = np.where((sp == 0) & obs)[0]
    for vv in np.unique(vid_all[tr_all]):
        r = tr_all[vid_all[tr_all] == vv]; r = r[np.argsort(ts_all[r], kind="stable")]
        t_start = ts_all[r[int(float(bc["position"]) * (len(r) - 1))]]
        t_end = t_start + np.timedelta64(int(bc["minutes"]), "m")
        b7.append(r[(ts_all[r] >= t_start) & (ts_all[r] < t_end)])
    b7 = np.sort(np.concatenate(b7))
    U = np.union1d(tr, b7)
    Fu = features(U); Fev = features(ev)
    Fu["s6n"] = np.nan_to_num(Fu["s6"]); Fev["s6n"] = np.nan_to_num(Fev["s6"])
    pos = {r: i for i, r in enumerate(U)}
    METHODS = {"m2_linear": ("linear", "m2"), "m1_linear": ("linear", "m1"), "linear_6h": ("linear", "s6n"),
               "xgb_6h": ("xgb", "s6"), "xgb_10m": ("xgb", "x10")}
    if only_m2:                                       # P2: baselines are identical to P1's (same rows)
        METHODS = {"m2_linear": METHODS["m2_linear"]}

    def fit_all(rows):
        ii = np.array([pos[r] for r in rows]); yy = y_all[rows]
        if len(np.unique(yy)) < 2:
            return None
        out_ = {}
        for name, (fam, key) in METHODS.items():
            fn = fit_linear if fam == "linear" else fit_xgb
            out_[name] = (fn(task, Fu[key][ii], yy, vid_all[rows], ts_all[rows]), key)
        return out_

    preds, infos = [], {}

    def predict(fits, erows, cond):
        ei = np.searchsorted(ev, erows)
        for name, (f, key) in fits.items():
            pred, pr = f.predict(Fev[key][ei])
            df = pd.DataFrame({"row": erows, "vessel_id": vid_all[erows], "ts_last": ts_all[erows],
                               "y_true": y_all[erows], "y_pred": pred, "method": name, "condition": cond})
            for j in range(pr.shape[1]):
                df[f"p_{j}"] = pr[:, j]
            preds.append(df)

    for cond in C["conditions"]:
        if cond == "full":
            fits = fit_all(tr); predict(fits, ev, cond)
            infos[cond] = {k: f.info for k, (f, _) in fits.items()}
        elif cond == "7d":
            fits = fit_all(b7)
            if fits:
                predict(fits, ev, cond); infos[cond] = {"n_train": int(len(b7))}
        else:                                             # lovo
            for vv in np.unique(vid_all[ev]):
                fits = fit_all(tr[vid_all[tr] != vv])
                if fits:
                    predict(fits, ev[vid_all[ev] == vv], cond)
            infos[cond] = {"vessels": [int(x) for x in np.unique(vid_all[ev])]}
    P_ = pd.concat(preds, ignore_index=True)
    P_.to_parquet(out / "predictions.parquet", index=False)
    mv = pd.concat([vessel_metrics(task, g).assign(method=m, condition=c)
                    for (m, c), g in P_.groupby(["method", "condition"])], ignore_index=True)
    mv.to_csv(out / "metrics_vessel.csv", index=False)
    write_json(out / "info.json", {"task": task, "n_train": int(len(tr)), "n_eval": int(len(ev)),
                                   "n_7d": int(len(b7)), "kept_channels": keep, "blocked": sorted(block),
                                   "class_counts_train": {int(k): int(c) for k, c in
                                                          zip(*np.unique(y_all[tr], return_counts=True))},
                                   "fits": infos})
    finish(out, "ok", [out / "predictions.parquet", out / "metrics_vessel.csv", out / "info.json"], t0=t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pretrain", "eval"])
    ap.add_argument("--task")
    ap.add_argument("--variant", default="p1", choices=sorted(VARIANTS))
    ap.add_argument("--max_steps", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()
    if a.max_steps:
        global _P1
        _P1 = protocol()["P1"]
        _P1["pretrain"]["max_steps"] = a.max_steps; _P1["pretrain"]["warmup_steps"] = 1
        _P1["pretrain"]["early_stopping"].update(eval_every=max(1, a.max_steps // 2), min_steps=a.max_steps,
                                                 val_batches=2)
        _P1["eval"].update(train_cap=3000, eval_cap=3000)
    if a.cmd == "pretrain":
        pretrain(a.variant)
    else:
        run_eval(a.task, a.variant, only_m2=a.variant != "p1")


if __name__ == "__main__":
    main()
