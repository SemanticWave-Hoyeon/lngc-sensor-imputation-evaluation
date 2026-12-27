"""U2: sensor-gap imputation (protocol addendum `U2`).

    python -m explore.impute
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from .common import active_channels, finish, fold_dir, protocol, run_dir, write_json

if protocol()["P3"].get("hf_home"):                       # optional Hugging Face cache directory
    os.environ.setdefault("HF_HOME", str(protocol()["P3"]["hf_home"]))

import torch  # noqa: E402

from lngc_ssl.data import schema as sch  # noqa: E402

from .longctx import Grid, anchor_minutes  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
L = 512
BA = False


def load_recon(ckpt: str | None):
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained(protocol()["P3"]["models"]["moment_small"]["repo"],
                                       model_kwargs={"task_name": "reconstruction"})
    m.init()
    if ckpt:
        st = torch.load(run_dir(ckpt) / "model.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(st["model"], strict=False)
    return m.to(DEV).eval()


@torch.no_grad()
def moment_fill(m, x: np.ndarray, obs: np.ndarray, gap: np.ndarray, batch: int = 512) -> np.ndarray:
    """x, obs, gap (N, L). Returns reconstruction (N, L); the gap is hidden from the model."""
    out = np.zeros_like(x, dtype=np.float32)
    vis = obs & ~gap
    xin = np.where(vis, x, 0.0).astype(np.float32)
    for b in range(0, len(x), batch):
        xb = torch.from_numpy(xin[b:b + batch]).to(DEV)[:, None, :]
        ib = torch.from_numpy(vis[b:b + batch].astype(np.float32)).to(DEV)
        mk = torch.from_numpy((~gap[b:b + batch]).astype(np.int64)).to(DEV)
        with torch.autocast(device_type=DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            rec = m(x_enc=xb, input_mask=ib, mask=mk).reconstruction
        out[b:b + len(xb)] = rec[:, 0].float().cpu().numpy()
    return np.nan_to_num(out)


def anchor(pred, x, obs, gap):
    """U2d boundary anchoring: shift the reconstruction inside the gap by the linear
    interpolation of its errors at the last visible minute before and the first after."""
    out = pred.copy()
    idx = np.arange(x.shape[1])
    for i in range(len(x)):
        vis = obs[i] & ~gap[i]
        g = np.where(gap[i])[0]
        before = idx[vis & (idx < g.min())]; after = idx[vis & (idx > g.max())]
        if len(before) == 0 and len(after) == 0:
            continue
        eb = pred[i, before[-1]] - x[i, before[-1]] if len(before) else None
        ea = pred[i, after[0]] - x[i, after[0]] if len(after) else None
        if eb is None:
            corr = np.full(len(g), ea)
        elif ea is None:
            corr = np.full(len(g), eb)
        else:
            t0, t1 = before[-1], after[0]
            corr = eb + (ea - eb) * (g - t0) / (t1 - t0)
        out[i, g] = pred[i, g] - corr
    return out


def simple_fill(x, obs, gap, kind):
    out = np.zeros_like(x, dtype=np.float32)
    idx = np.arange(x.shape[1])
    for i in range(len(x)):
        vis = obs[i] & ~gap[i]
        g = np.where(gap[i])[0]
        before = idx[vis & (idx < g.min())]; after = idx[vis & (idx > g.max())]
        if kind == "ffill" or len(after) == 0:
            out[i, g] = x[i, before[-1]] if len(before) else 0.0
        else:
            if len(before) == 0:
                out[i, g] = x[i, after[0]]
            else:
                t0, t1 = before[-1], after[0]
                out[i, g] = x[i, t0] + (x[i, t1] - x[i, t0]) * (g - t0) / (t1 - t0)
    return out


def lin_fill_all(X, O, gap):
    """Linear interpolation over `gap` for every (window, channel); X, O (N, D, L)."""
    N, D, _ = X.shape
    flat = simple_fill(X.reshape(N * D, -1), O.reshape(N * D, -1), np.tile(gap, (N * D, 1)), "linear")
    return flat.reshape(N, D, -1)


def lin_features(X, O, gap, w_idx, j_idx, with_others: bool):
    """Rows = (pair k, gap minute t) for window w_idx[k], channel j_idx[k]. Only RELATIVE features
    (absolute levels let trees memorise windows): position, gap length, channel id, boundary jump,
    slopes before / after the gap, local roughness, and (single scenario) the other channels'
    deviation from their own linear interpolation. Returns F, kk, tt, lin (to add back)."""
    gi = np.where(gap)[0]; g = len(gi); a, b = gi[0], gi[-1]; w = 16
    K = len(w_idx)
    xj = X[w_idx, j_idx]; oj = O[w_idx, j_idx]
    linj = simple_fill(xj, oj, np.tile(gap, (K, 1)), "linear")
    pre = np.where(oj[:, a - w:a], xj[:, a - w:a], np.nan); post = np.where(oj[:, b + 1:b + 1 + w], xj[:, b + 1:b + 1 + w], np.nan)
    with np.errstate(all="ignore"):
        jump = np.nanmean(post[:, :2], 1) - np.nanmean(pre[:, -2:], 1)
        s_pre = (pre[:, -1] - pre[:, 0]) / w; s_post = (post[:, -1] - post[:, 0]) / w
        rough = np.nanstd(np.diff(np.where(oj, xj, np.nan), axis=1), 1)
    kk = np.repeat(np.arange(K), g); tt = np.tile(gi, K)
    lin = linj[kk, tt]
    pos = (tt - a) / max(g - 1, 1)
    cols = [pos, np.full(len(kk), g, np.float32), j_idx[kk].astype(np.float32), jump[kk], s_pre[kk], s_post[kk],
            rough[kk], pos * jump[kk], pos * (1 - pos) * (s_post[kk] - s_pre[kk]) * g]
    if with_others:
        uw, inv = np.unique(w_idx, return_inverse=True)
        LFu = lin_fill_all(X[uw], O[uw], gap)                                   # (U, D, L)
        D = X.shape[1]; dI = np.arange(D)[None, :]
        wk = w_idx[kk][:, None]; uk = inv[kk][:, None]; tk = tt[:, None]
        dev = np.where(O[wk, dI, tk], X[wk, dI, tk] - LFu[uk, dI, tk], np.nan)
        dev[np.arange(len(kk)), j_idx[kk]] = np.nan
        F = np.column_stack(cols + [dev])
    else:
        F = np.column_stack(cols)
    return F.astype(np.float32), kk, tt, lin


def main() -> None:
    import xgboost as xgb
    t0 = time.time()
    C = protocol()["U2"]
    import sys
    global BA
    BA = "--ba" in sys.argv
    name = "u2d__impute" if BA else ("u2b__impute" if "--u2b" in sys.argv else "u2__impute")
    out = run_dir(name); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(C["seed"]))
    G = Grid(); A = pd.read_parquet(fold_dir("time") / "anchors.parquet")
    ch = active_channels("C39"); cols = np.array([sch.SENSOR_NAME_TO_ID[c] for c in ch]); D = len(ch)
    sp = A["split"].to_numpy(); vid = A["vessel_id"].to_numpy(); em = anchor_minutes(A)
    # ---- cross-channel XGBoost per channel, trained on train-split minutes (label-free regression)
    trm = rng.choice(np.where(sp == 0)[0], 60000, replace=False)
    Xtr, Otr = G.windows(vid[trm], em[trm], cols, 1)
    Xtr, Otr = Xtr[:, :, 0], ~Otr[:, :, 0]
    xgbs = []
    for j in range(D):
        keep = np.arange(D) != j
        F = np.where(Otr[:, keep], Xtr[:, keep], np.nan)
        ok = Otr[:, j]
        mdl = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8,
                               tree_method="hist", device="cuda" if DEV.type == "cuda" else "cpu")
        mdl.fit(F[ok], Xtr[ok, j]); xgbs.append(mdl)
    print(f"[u2] xgb trained ({time.time() - t0:.0f}s)", flush=True)
    # ---- xgb_lin (U2b): learn to correct linear interpolation on simulated train-split gaps
    trw = rng.choice(np.where(sp == 0)[0], 2500, replace=False)
    Xw, Mw = G.windows(vid[trw], em[trw], cols, L); Ow = ~Mw
    xl = {}
    for sc in ("single", "outage"):
        Fs, ys = [], []
        for g in C["gaps_min"]:
            s0 = (L // 2 - g // 2) // 8 * 8
            gap = np.zeros(L, bool); gap[s0:s0 + g] = True
            us = Ow[:, :, gap].all(2) & (Ow.mean(2) >= 0.9)
            wi = np.where(us.any(1))[0]
            jj = np.array([rng.choice(np.where(us[i])[0]) for i in wi])
            F, kk, tt, lin = lin_features(Xw, Ow, gap, wi, jj, sc == "single")
            Fs.append(F); ys.append(Xw[wi[kk], jj[kk], tt] - lin)          # residual over linear interpolation
        F = np.concatenate(Fs); y = np.concatenate(ys)
        if len(F) > 400000:
            k = rng.choice(len(F), 400000, replace=False); F, y = F[k], y[k]
        xl[sc] = xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, min_child_weight=50, reg_lambda=5.0, tree_method="hist",
                                  device="cuda" if DEV.type == "cuda" else "cpu").fit(F, y)
    print(f"[u2] xgb_lin trained ({time.time() - t0:.0f}s)", flush=True)
    models = {"moment_zs": load_recon(None), "moment_dapt_head": load_recon("tsfm__dapt_headonly_void"),
              "moment_dapt": load_recon("tsfm__dapt")}
    if (run_dir("tsfm__dapt_span") / "model.pt").exists():
        models["moment_dapt_span"] = load_recon("tsfm__dapt_span")
    st = torch.load(run_dir("tsfm__dapt") / "model.pt", map_location="cpu", weights_only=False)
    assert st.get("encoder_trained", False), "full DAPT checkpoint required"
    # ---- evaluation windows
    va = np.where(sp == 1)[0]
    rows = np.concatenate([rng.choice(va[vid[va] == v], int(C["windows_per_vessel"]), replace=False)
                           for v in np.unique(vid[va])])
    X, M = G.windows(vid[rows], em[rows], cols, L); O = ~M
    res = []
    for g in C["gaps_min"]:
        s0 = (L // 2 - g // 2) // 8 * 8
        gap = np.zeros(L, bool); gap[s0:s0 + g] = True
        # usable (window, channel): gap fully observed and >= 90% of the window observed
        usable = O[:, :, gap].all(2) & (O.mean(2) >= 0.9)
        # ---- single-channel gap: one usable channel per window
        wi = np.where(usable.any(1))[0]
        cj = np.array([rng.choice(np.where(usable[i])[0]) for i in wi])
        xs, os_ = X[wi, cj], O[wi, cj]; gs = np.tile(gap, (len(wi), 1))
        preds = {"ffill": simple_fill(xs, os_, gs, "ffill"), "linear": simple_fill(xs, os_, gs, "linear")}
        for k, m in models.items():
            preds[k] = moment_fill(m, xs, os_, gs)
            if BA:
                preds[k + "_ba"] = anchor(preds[k], xs, os_, gs)
        px = np.zeros_like(xs)
        for j in np.unique(cj):
            sel = np.where(cj == j)[0]; keep = np.arange(D) != j
            Fg = np.where(O[wi[sel]][:, keep][:, :, gap], X[wi[sel]][:, keep][:, :, gap], np.nan)   # (n, D-1, g)
            Fg = Fg.transpose(0, 2, 1).reshape(-1, D - 1)
            px[np.ix_(sel, np.where(gap)[0])] = xgbs[j].predict(Fg).reshape(len(sel), g)
        preds["xgb_cross"] = px
        F, kk, tt, lin = lin_features(X, O, gap, wi, cj, True)
        pl = np.zeros_like(xs); pl[kk, tt] = lin + xl["single"].predict(F); preds["xgb_lin"] = pl
        for meth, p in preds.items():
            err = np.abs(p[:, gap] - xs[:, gap]).mean(1)
            for v in np.unique(vid[rows[wi]]):
                mv = vid[rows[wi]] == v
                res.append({"scenario": "single", "gap": g, "method": meth, "vessel_id": int(v),
                            "mae": float(err[mv].mean()), "n": int(mv.sum())})
        # ---- telemetry outage: every channel gapped at once (cross-channel models cannot help)
        wi2, cj2 = np.where(usable)
        xs2, os2 = X[wi2, cj2], O[wi2, cj2]; gs2 = np.tile(gap, (len(wi2), 1))
        preds2 = {"ffill": simple_fill(xs2, os2, gs2, "ffill"), "linear": simple_fill(xs2, os2, gs2, "linear")}
        F2, kk2, tt2, lin2 = lin_features(X, O, gap, wi2, cj2, False)
        p2 = np.zeros_like(xs2); p2[kk2, tt2] = lin2 + xl["outage"].predict(F2); preds2["xgb_lin"] = p2
        for k, m in models.items():
            preds2[k] = moment_fill(m, xs2, os2, gs2)
            if BA:
                preds2[k + "_ba"] = anchor(preds2[k], xs2, os2, gs2)
        for meth, p in preds2.items():
            err = np.abs(p[:, gap] - xs2[:, gap]).mean(1)
            df = pd.DataFrame({"v": vid[rows[wi2]], "c": cj2, "e": err})
            for v, gv in df.groupby("v"):
                res.append({"scenario": "outage", "gap": g, "method": meth, "vessel_id": int(v),
                            "mae": float(gv.groupby("c").e.mean().mean()), "n": int(len(gv))})
        print(f"[u2] gap {g} done ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(res); R.to_csv(out / "metrics_vessel.csv", index=False)
    S = R.groupby(["scenario", "gap", "method"]).mae.mean().unstack().round(4)
    (out / "summary.md").write_text(S.to_markdown(), encoding="utf-8")
    write_json(out / "info.json", {"n_windows": int(len(rows)), "channels": ch})
    finish(out, "ok", [out / "metrics_vessel.csv", out / "summary.md", out / "info.json"], t0=t0)
    print(S.to_string())


if __name__ == "__main__":
    main()
