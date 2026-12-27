"""P3: time-series foundation models as label-free embedding models (protocol addendum `P3`).

  zero-shot : public MOMENT-1-small and Mantis-8M, frozen
  DAPT      : MOMENT-1-small further trained with its own masked-patch reconstruction on
              unlabeled training windows of the five fleet-Beta vessels (no labels), then frozen

Every model is channel-independent: each of the C39 channels of a window is one univariate
series (512 steps; the last 360 minutes observed, i.e. exactly P1's information, the first
152 steps padding). Per-channel embeddings are reduced with a label-free per-channel PCA
fitted on unlabeled training windows and concatenated. Rows, tasks, source-blind channel
blocks, conditions and baselines are those of P1 (explore/longctx.py), so the P1 metric files
are the comparison.

    python -m explore.tsfm dapt
    python -m explore.tsfm pca --model moment_small|moment_small_dapt|mantis8m
    python -m explore.tsfm eval --model ... --task T3|VS|LD
"""
from __future__ import annotations

import argparse
import math
import os
import time
from typing import Dict

import numpy as np
import pandas as pd

from .common import active_channels, finish, fold_dir, protocol, run_dir, write_json

if protocol()["P3"].get("hf_home"):                       # optional Hugging Face cache directory
    os.environ.setdefault("HF_HOME", str(protocol()["P3"]["hf_home"]))

import torch  # noqa: E402

from lngc_ssl.data import schema as sch  # noqa: E402

from .longctx import Grid, anchor_minutes, task_labels  # noqa: E402


def cfg() -> Dict:
    return protocol()["P3"]


def p1() -> Dict:
    return protocol()["P1"]


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAUSE_S = float(os.environ.get("TSFM_PAUSE_MS", "0")) / 1000.0
AMP = dict(device_type=DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda")


# ------------------------------------------------------------------- models
def load_moment(task_name: str = "embedding", dapt: bool = False, repo: str | None = None):
    from momentfm import MOMENTPipeline
    # momentfm freezes the patch embedder and the encoder by default; DAPT must train them
    m = MOMENTPipeline.from_pretrained(repo or cfg()["models"]["moment_small"]["repo"],
                                       model_kwargs={"task_name": task_name, "freeze_encoder": False,
                                                     "freeze_embedder": False, "freeze_head": False})
    m.init()
    if dapt:
        st = torch.load(run_dir("tsfm__dapt") / "model.pt", map_location="cpu", weights_only=False)
        missing, unexpected = m.load_state_dict(st["model"], strict=False)
        enc_missing = [k for k in missing if "encoder" in k]
        assert not enc_missing, f"DAPT encoder weights missing: {enc_missing[:5]}"
        assert st.get("encoder_trained", False), "DAPT checkpoint predates the unfrozen-encoder fix"
    return m.to(DEV).eval()


class Embedder:
    """(N, 512) float32 series + (N, 512) observed mask -> (N, E) embeddings."""

    def __init__(self, key: str):
        self.key = key
        if key.startswith("moment"):
            self.m = load_moment("embedding", dapt=key.endswith("_dapt"))
            self.dim = 512
        else:
            from mantis.architecture import Mantis8M
            self.m = Mantis8M(device=str(DEV)).from_pretrained(cfg()["models"]["mantis8m"]["repo"]).to(DEV).eval()
            self.dim = 256

    @torch.no_grad()
    def __call__(self, x: np.ndarray, obs: np.ndarray, batch: int = 2048) -> np.ndarray:
        out = np.zeros((len(x), self.dim), np.float32)
        for b in range(0, len(x), batch):
            xb = torch.from_numpy(x[b:b + batch]).to(DEV); ob = torch.from_numpy(obs[b:b + batch]).to(DEV).float()
            with torch.autocast(**AMP):
                if self.key.startswith("moment"):
                    z = self.m(x_enc=xb[:, None, :], input_mask=ob).embeddings
                else:
                    # Mantis has no input mask: use the observed 360 min, missing -> window mean,
                    # interpolated to its native 512 steps
                    L = int(cfg()["observed_min"])
                    v = xb[:, -L:]; o = ob[:, -L:]
                    mu = (v * o).sum(1, keepdim=True) / o.sum(1, keepdim=True).clamp(min=1)
                    v = torch.where(o > 0, v, mu)
                    v = torch.nn.functional.interpolate(v[:, None, :], size=512, mode="linear", align_corners=False)
                    z = self.m(v)
            out[b:b + len(xb)] = z.float().cpu().numpy()
        # near-constant or nearly empty series can give non-finite values after instance
        # normalisation; they carry no information, so they become zero vectors
        bad = ~np.isfinite(out).all(1)
        if bad.any():
            out[bad] = 0.0
            self.n_nonfinite = getattr(self, "n_nonfinite", 0) + int(bad.sum())
        return out


# ------------------------------------------------------------------ windows
def series(G: Grid, vids, ends, cols):
    """x, obs (N, D, 512): last observed_min minutes observed, the rest padding."""
    C = cfg(); L = int(C["context_min"]); Lo = int(C["observed_min"])
    x, miss = G.windows(vids, ends, cols, L)
    miss[:, :, :L - Lo] = True
    x[miss] = 0.0
    return x, (~miss)


def channel_embed(E: Embedder, G: Grid, vids, ends, cols, pca=None, chunk: int = 512):
    """(N, D, k) PCA-reduced per-channel embeddings + (N, D) observed share."""
    N, D = len(vids), len(cols)
    k = int(cfg()["pca_per_channel"]) if pca is not None else E.dim
    Z = np.zeros((N, D, k), np.float32); share = np.zeros((N, D), np.float32)
    for s in range(0, N, chunk):
        x, obs = series(G, vids[s:s + chunk], ends[s:s + chunk], cols)
        n = len(x)
        flat_x = x.reshape(n * D, -1); flat_o = obs.reshape(n * D, -1)
        z = E(flat_x, flat_o).reshape(n, D, -1)
        sh = obs[:, :, -int(cfg()["observed_min"]):].mean(2)
        z[sh == 0] = 0.0
        if pca is not None:
            for j in range(D):
                z_j = (z[:, j] - pca["mean"][j]) @ pca["comp"][j].T
                Z[s:s + n, j] = np.where(sh[:, j:j + 1] > 0, z_j, 0.0)
        else:
            Z[s:s + n] = z
        share[s:s + n] = sh
    return Z, share


# --------------------------------------------------------------------- DAPT
def span_mask(os_: np.ndarray, r: np.random.Generator, span_min=(16, 128)) -> np.ndarray:
    """(B, L) int mask, 0 = hidden: 1-2 contiguous spans of 16..128 min aligned to 8-step patches."""
    lo, hi = span_min
    B, Lw = os_.shape; mk = np.ones((B, Lw), np.int64)
    first = Lw - int(cfg()["observed_min"])
    for b in range(B):
        for _ in range(int(r.integers(1, 3))):
            ln = int(r.choice(np.arange(lo, hi + 1, 8)))
            st = int(r.integers(first // 8, (Lw - ln) // 8 + 1)) * 8
            mk[b, st:st + ln] = 0
    return mk


def dapt(span: bool = False, seed=None, scratch: bool = False, large: bool = False) -> None:
    from momentfm.utils.masking import Masking
    t0 = time.time()
    C = cfg(); DC = dict(C["dapt"]); ES = DC["early_stopping"]
    U2B = protocol()["U2b"] if span else {}         # read once: re-reading the YAML every step races with uploads
    if span:
        DC["max_steps"] = int(U2B["max_steps"])
    if seed is not None:
        DC["seed"] = int(seed)
    if large:                                         # U12: MOMENT-1-large, same data / objective / schedule shape
        L12 = protocol()["U12"]["moment_large"]
        DC.update(batch_size=int(L12["batch_size"]), max_steps=int(L12["max_steps"]))
        DC["early_stopping"] = ES = dict(ES, min_steps=int(L12["min_steps"]), eval_every=int(L12["eval_every"]))
    base = "tsfm__dapt_span" if span else ("tsfm__scratch" if scratch else ("tsfm__dapt_large" if large else "tsfm__dapt"))
    out = run_dir(base if seed is None else f"{base}__s{int(seed)}"); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(DC["seed"])); torch.manual_seed(int(DC["seed"]))
    G = Grid()
    A = pd.read_parquet(fold_dir("time") / "anchors.parquet")
    ch = active_channels(p1()["variant"]); cols = np.array([sch.SENSOR_NAME_TO_ID[c] for c in ch])
    sp = A["split"].to_numpy(); vid = A["vessel_id"].to_numpy(); em = anchor_minutes(A)
    tr = np.where(sp == 0)[0][::int(DC["anchor_stride"])]
    va = np.where(sp == 1)[0]
    B = int(DC["batch_size"])
    va = np.random.default_rng(12345).choice(va, int(ES["val_batches"]) * B, replace=False)
    m = load_moment("reconstruction", repo="AutonLab/MOMENT-1-large" if large else None)
    if scratch:                                       # U2H H4: same architecture, random initial weights
        torch.manual_seed(int(DC["seed"]))
        for mod in m.modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
        for name, prm in m.named_parameters():        # T5 layer norms have no reset_parameters()
            if "layer_norm" in name and prm.dim() == 1:
                with torch.no_grad():
                    prm.fill_(1.0)
        DC["max_steps"] = 60000
    if span:                                          # continue from the (encoder-trained) DAPT checkpoint
        st0 = torch.load(run_dir("tsfm__dapt") / "model.pt", map_location="cpu", weights_only=False)
        assert st0.get("encoder_trained", False)
        m.load_state_dict(st0["model"])
    m.train()
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in m.parameters())
    print(f"[dapt] trainable {n_train:,} / {n_all:,}", flush=True)
    assert n_train > 0.9 * n_all, "encoder is still frozen"
    masker = Masking(mask_ratio=float(DC["mask_ratio"]))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=float(DC["lr"]),
                            weight_decay=float(DC["weight_decay"]))
    total = int(DC["max_steps"]); warm = int(DC["warmup_steps"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    def draw(rows, r):
        """One observed channel per window (>= 50% of the observed span present)."""
        x, obs = series(G, vid[rows], em[rows], cols)
        Lo = int(C["observed_min"])
        share = obs[:, :, -Lo:].mean(2)
        sd = np.where(obs[:, :, -Lo:], x[:, :, -Lo:], np.nan)
        with np.errstate(all="ignore"):
            sd = np.nan_to_num(np.nanstd(sd, 2))
        ok = (share >= 0.5) & (sd > 1e-4)                  # observed and not constant
        pick = np.array([r.choice(np.where(o)[0]) if o.any() else int(np.argmax(s)) for o, s in zip(ok, share)])
        return x[np.arange(len(rows)), pick], obs[np.arange(len(rows)), pick].astype(np.float32)

    def loss_of(xs, os_, mask_seed=None):
        xb = torch.from_numpy(xs).to(DEV)[:, None, :]; ob = torch.from_numpy(os_).to(DEV)
        if mask_seed is not None:
            torch.manual_seed(mask_seed)
        r = np.random.default_rng(mask_seed) if mask_seed is not None else rng
        if span and r.random() < float(U2B["span_prob"]):
            mk = torch.from_numpy(span_mask(os_, r, U2B["span_min"])).to(DEV)
        else:
            mk = masker.generate_mask(x=xb, input_mask=ob).to(DEV).long()
        # drop series whose VISIBLE part is too short or constant before the forward pass:
        # their instance normalisation divides by ~0 and the backward pass spreads NaN to all weights
        vis = (ob > 0) & (mk > 0)
        vx = torch.where(vis, xb[:, 0], torch.zeros_like(xb[:, 0]))
        n = vis.sum(1).clamp(min=1)
        mu = vx.sum(1) / n
        sd = torch.sqrt((torch.where(vis, (xb[:, 0] - mu[:, None]) ** 2, torch.zeros_like(vx))).sum(1) / n)
        keep = (vis.sum(1) >= 64) & (sd > 1e-3)
        if keep.sum() == 0:
            return torch.zeros((), device=DEV, requires_grad=True)
        xb, ob, mk = xb[keep], ob[keep], mk[keep]
        with torch.autocast(**AMP):
            rec = m(x_enc=xb, input_mask=ob, mask=mk).reconstruction
        rec = rec.float()
        # a series whose visible part is (almost) constant gives non-finite values after
        # instance normalisation; it carries no learnable signal and is left out of the loss
        fin = torch.isfinite(rec).all(-1).all(-1).float()[:, None, None]
        w = ((mk == 0) & (ob > 0)).float()[:, None, :] * fin
        return (((torch.nan_to_num(rec) - xb) ** 2) * w).sum() / w.sum().clamp(min=1.0)

    vr = np.random.default_rng(12345)
    vbatches = [draw(va[i * B:(i + 1) * B], vr) for i in range(int(ES["val_batches"]))]

    @torch.no_grad()
    def validate():
        m.eval(); tot = 0.0
        for i, (xs, os_) in enumerate(vbatches):
            tot += float(loss_of(xs, os_, mask_seed=1000 + i))
        m.train()
        return tot / len(vbatches)

    v0 = validate()
    hist, best, best_step, bad, stopped = [[0, v0]], v0, 0, 0, None
    n_skipped = 0
    torch.save({"model": m.state_dict(), "step": 0, "encoder_trained": True}, out / "model.pt")
    print(f"[dapt] zero-shot val {v0:.5f}", flush=True)
    for step in range(1, total + 1):
        xs, os_ = draw(rng.choice(tr, B, replace=False), rng)
        loss = loss_of(xs, os_)
        if not torch.isfinite(loss):
            n_skipped += 1
            continue
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if not torch.isfinite(gn):                    # never apply a non-finite update
            n_skipped += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step(); sched.step()
        if PAUSE_S:                                   # thermal duty cycle (GPU fell off the bus twice under sustained load)
            time.sleep(PAUSE_S)
        if step % 500 == 0:
            print(f"[dapt] step {step} loss {float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step % int(ES["eval_every"]) == 0:
            v = validate(); hist.append([step, v])
            if v < best * (1 - float(ES["min_rel_improvement"])):
                best, best_step, bad = v, step, 0
                torch.save({"model": m.state_dict(), "step": step, "encoder_trained": True}, out / "model.pt")
            else:
                bad += 1
            print(f"[dapt] val {v:.5f} best {best:.5f}@{best_step} bad {bad}", flush=True)
            write_json(out / "early_stopping.json", {"history": hist, "best": best, "best_step": best_step})
            if bad >= int(ES["patience_evals"]) and step >= int(ES["min_steps"]):
                stopped = step
                break
    write_json(out / "dapt_info.json", {"zero_shot_val": v0, "best_val": best, "best_step": best_step,
                                        "stopped_at": stopped, "n_train_ends": int(len(tr)), "config": DC,
                                        "skipped_nonfinite_steps": n_skipped})
    finish(out, "ok", [out / "model.pt", out / "dapt_info.json"], t0=t0,
           extra={"zero_shot_val": v0, "best_val": best, "best_step": best_step})


# ---------------------------------------------------------------------- PCA
def fit_pca(key: str) -> None:
    from sklearn.decomposition import PCA
    t0 = time.time()
    C = cfg()
    out = run_dir(f"tsfm__pca__{key}"); out.mkdir(parents=True, exist_ok=True)
    G = Grid(); A = pd.read_parquet(fold_dir("time") / "anchors.parquet")
    ch = active_channels(p1()["variant"]); cols = np.array([sch.SENSOR_NAME_TO_ID[c] for c in ch])
    sp = A["split"].to_numpy()
    rows = np.sort(np.random.default_rng(31).choice(np.where(sp == 0)[0], int(C["pca_fit_windows"]), replace=False))
    E = Embedder(key)
    Z, share = channel_embed(E, G, A["vessel_id"].to_numpy()[rows], anchor_minutes(A)[rows], cols)
    k = int(C["pca_per_channel"])
    mean = np.zeros((len(ch), E.dim), np.float32); comp = np.zeros((len(ch), k, E.dim), np.float32)
    evr = []
    for j in range(len(ch)):
        ok = share[:, j] > 0
        if ok.sum() < k + 1:
            evr.append(0.0); continue
        p = PCA(n_components=k, random_state=0).fit(Z[ok, j])
        mean[j] = p.mean_; comp[j] = p.components_; evr.append(float(p.explained_variance_ratio_.sum()))
    np.savez(out / "pca.npz", mean=mean, comp=comp)
    write_json(out / "pca_info.json", {"model": key, "channels": ch, "explained_variance": dict(zip(ch, evr))})
    finish(out, "ok", [out / "pca.npz", out / "pca_info.json"], t0=t0)


# --------------------------------------------------------------------- eval
def run_eval(key: str, task: str) -> None:
    from .metrics import vessel_metrics
    from .models import fit_linear
    t0 = time.time()
    C1 = p1(); E1 = C1["eval"]
    out = run_dir(f"tsfm__eval__{key}__{task}"); out.mkdir(parents=True, exist_ok=True)
    G = Grid(); A = pd.read_parquet(fold_dir("time") / "anchors.parquet")
    # ---- rows exactly as explore/longctx.run_eval
    y_all, obs = task_labels(task, A, G)
    sp = A["split"].to_numpy(); vid_all = A["vessel_id"].to_numpy(); em_all = anchor_minutes(A)
    ts_all = A["ts_last"].to_numpy()
    rng = np.random.default_rng(int(E1["cap_seed"]))
    tr = np.where((sp == 0) & obs)[0]; ev = np.where((sp == 1) & obs)[0]
    tr = np.sort(rng.choice(tr, min(len(tr), int(E1["train_cap"])), replace=False))
    ev = np.sort(rng.choice(ev, min(len(ev), int(E1["eval_cap"])), replace=False))
    bc = C1["block_7d"]; b7 = []
    tr_all = np.where((sp == 0) & obs)[0]
    for vv in np.unique(vid_all[tr_all]):
        r = tr_all[vid_all[tr_all] == vv]; r = r[np.argsort(ts_all[r], kind="stable")]
        t_start = ts_all[r[int(float(bc["position"]) * (len(r) - 1))]]
        t_end = t_start + np.timedelta64(int(bc["minutes"]), "m")
        b7.append(r[(ts_all[r] >= t_start) & (ts_all[r] < t_end)])
    b7 = np.sort(np.concatenate(b7))
    U = np.union1d(tr, b7)
    # ---- features: blocked channels are simply not embedded
    ch = active_channels(C1["variant"]); block = set(C1["tasks"][task]["block"])
    keep = [c for c in ch if c not in block]
    cols = np.array([sch.SENSOR_NAME_TO_ID[c] for c in keep])
    idx = [ch.index(c) for c in keep]
    pz = np.load(run_dir(f"tsfm__pca__{key}") / "pca.npz")
    pca = {"mean": pz["mean"][idx], "comp": pz["comp"][idx]}
    E = Embedder(key)

    # sparse conditions (amendment A1): N random labelled train windows per vessel, 3 reps
    SP = protocol()["P3_sparse"]; sparse = {}
    for n in SP["per_vessel"]:
        for rep in range(int(SP["reps"])):
            rr = np.random.default_rng(int(SP["seed"]) * 100 + rep)
            sparse[f"n{n}_r{rep}"] = np.sort(np.concatenate(
                [rr.choice(tr_all[vid_all[tr_all] == vv], min(n, int((vid_all[tr_all] == vv).sum())), replace=False)
                 for vv in np.unique(vid_all[tr_all])]))
    U = np.union1d(U, np.concatenate(list(sparse.values())))
    with_baselines = key == "moment_small"
    with_m1 = key == "moment_small_dapt"
    m1 = None
    if with_m1:
        from .extract import embed_arrays, encoder_path, load_encoder as load_m1
        m1 = load_m1(encoder_path("E2"), DEV)
    from .longctx import summary_features

    def feats(rows):
        out_ = {"emb": [], "scale": [], "m1": [], "s6": []}
        for s in range(0, len(rows), 4096):
            r = rows[s:s + 4096]
            Z, share = channel_embed(E, G, vid_all[r], em_all[r], cols, pca)
            out_["emb"].append(np.concatenate([Z.reshape(len(r), -1), share], 1))
            x, ob = series(G, vid_all[r], em_all[r], cols)
            Lo = int(cfg()["observed_min"]); xv = x[:, :, -Lo:]; ov = ob[:, :, -Lo:]
            cnt = np.maximum(ov.sum(2), 1)
            mu = (xv * ov).sum(2) / cnt
            sd = np.sqrt((((xv - mu[:, :, None]) ** 2) * ov).sum(2) / cnt)
            out_["scale"].append(np.concatenate([mu, sd], 1).astype(np.float32))
            if with_baselines:
                out_["s6"].append(summary_features(xv, ~ov))
            if with_m1:
                xa, ma = G.windows(vid_all[r], em_all[r], np.array([sch.SENSOR_NAME_TO_ID[c] for c in ch]), 10)
                blk = np.array([c in block for c in ch])
                ma[:, blk, :] = True; xa[:, blk, :] = 0.0
                m10 = ma.astype(np.uint8)
                sv = (10 - m10.sum(2)) >= int(np.ceil(protocol()["data"]["sensor_valid_ratio"] * 10))
                out_["m1"].append(embed_arrays(m1, xa, m10, sv, ch, DEV))
        F = {k: np.concatenate(v) for k, v in out_.items() if v}
        M = {key: F["emb"], f"{key}+scale": np.concatenate([F["emb"], F["scale"]], 1)}
        if with_m1:
            M[f"{key}+m1"] = np.concatenate([F["emb"], F["m1"]], 1)
        if with_baselines:
            M["xgb_6h"] = F["s6"]; M["linear_6h"] = np.nan_to_num(F["s6"])
        return M

    Fu, Fev = feats(U), feats(ev)
    pos = {r: i for i, r in enumerate(U)}
    preds = []
    from .models import fit_xgb

    def fit_predict(rows, erows, cond, methods):
        ii = np.array([pos[r] for r in rows]); yy = y_all[rows]
        if len(np.unique(yy)) < 2:
            return
        for meth in methods:
            fn = fit_xgb if meth == "xgb_6h" else fit_linear
            f = fn(task, Fu[meth][ii], yy, vid_all[rows], ts_all[rows])
            pred, pr = f.predict(Fev[meth][np.searchsorted(ev, erows)])
            df = pd.DataFrame({"row": erows, "vessel_id": vid_all[erows], "ts_last": ts_all[erows],
                               "y_true": y_all[erows], "y_pred": pred, "method": meth, "condition": cond})
            for j in range(pr.shape[1]):
                df[f"p_{j}"] = pr[:, j]
            preds.append(df)

    emb_methods = [m_ for m_ in Fu if m_ not in ("xgb_6h", "linear_6h")]
    for cond in C1["conditions"]:                    # P1 conditions: baselines already in lc__eval
        if cond == "full":
            fit_predict(tr, ev, cond, emb_methods)
        elif cond == "7d":
            fit_predict(b7, ev, cond, emb_methods)
        else:
            for vv in np.unique(vid_all[ev]):
                fit_predict(tr[vid_all[tr] != vv], ev[vid_all[ev] == vv], cond, emb_methods)
    for cond, rows in sparse.items():
        fit_predict(rows, ev, cond, list(Fu))
    P_ = pd.concat(preds, ignore_index=True)
    P_.to_parquet(out / "predictions.parquet", index=False)
    mv = pd.concat([vessel_metrics(task, g).assign(method=m_, condition=c)
                    for (m_, c), g in P_.groupby(["method", "condition"])], ignore_index=True)
    mv.to_csv(out / "metrics_vessel.csv", index=False)
    write_json(out / "info.json", {"model": key, "task": task, "n_train": int(len(tr)), "n_eval": int(len(ev)),
                                   "n_7d": int(len(b7)), "kept_channels": keep,
                                   "feature_dims": {k: int(v.shape[1]) for k, v in Fu.items()},
                                   "nonfinite_embeddings": int(getattr(E, "n_nonfinite", 0))})
    finish(out, "ok", [out / "predictions.parquet", out / "metrics_vessel.csv", out / "info.json"], t0=t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dapt", "pca", "eval"])
    ap.add_argument("--model")
    ap.add_argument("--task")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--span", action="store_true", help="U2b: continue DAPT with span masking")
    ap.add_argument("--seed", type=int, default=None, help="U2G: DAPT seed (default protocol seed 11)")
    ap.add_argument("--scratch", action="store_true", help="U2H H4: random-init MOMENT trained like DAPT")
    ap.add_argument("--large", action="store_true", help="U12: DAPT of MOMENT-1-large")
    a = ap.parse_args()
    if a.smoke:                                       # tiny sizes for a pipeline check
        P = protocol()
        P["P3"]["pca_fit_windows"] = 300
        P["P3"]["dapt"].update(max_steps=20, eval_every=10, min_steps=20, batch_size=32)
        P["P3"]["dapt"]["early_stopping"].update(eval_every=10, min_steps=20, val_batches=2)
        P["P1"]["eval"].update(train_cap=2000, eval_cap=2000)
        globals()["cfg"] = lambda: P["P3"]; globals()["p1"] = lambda: P["P1"]
    if a.cmd == "dapt":
        dapt(span=a.span, seed=a.seed, scratch=a.scratch, large=a.large)
    elif a.cmd == "pca":
        fit_pca(a.model)
    else:
        run_eval(a.model, a.task)


if __name__ == "__main__":
    main()
