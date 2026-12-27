"""R16: ship-physics features in the within-window regression, on the U15-A key-tag series (protocol R16).

    python explore/r16_physics.py results_explore data/u10_windows
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from explore.impute_u8 import KEY_GROUPS_U8, corr_rows, reg_fill  # noqa: E402

R, D = Path(sys.argv[1]), Path(sys.argv[2])
L, K, R_TH = 512, 10, 0.95
man = json.loads((D / "manifest.json").read_text())
PHYS = {"n": r"/Shaft/Speed$", "shaftP": r"/Shaft/Power$", "load": r"/MainEngine\d?/Load$",
        "sog": r"/GPS1/Sog$", "geP": r"/GeneratorEngine\d/Power$|/DieselGenerator\d/Power$",
        "geF": r"GeneratorEngine/Fuel(Gas|Oil)/Ge\d.*MassFlow"}
TRANS = {"shaft power": {"n": (1, 2, 3), "load": (1, 2), "sog": (3,)},
         "ME power": {"n": (1, 2, 3), "shaftP": (1, 2), "sog": (3,)},
         "ME fuel": {"load": (1, 2), "shaftP": (1, 2), "n": (3,)},
         "GE fuel": {"geP": (1, 2)},
         "DG power": {"geF": (1, 2)},
         "ship speed": {"n": (1,), "shaftP": (1 / 3,), "load": (1 / 3,)}}


def ridge(F_vis, y, F_gap, lam=1e-3):
    ok = np.isfinite(F_vis).all(1) & np.isfinite(y)
    if ok.sum() < 32 or F_vis.shape[1] == 0 or not np.isfinite(F_gap).all():
        return None
    A, yy = F_vis[ok], y[ok]
    mu, sd = A.mean(0), A.std(0) + 1e-12
    Z = (A - mu) / sd
    beta = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ (yy - yy.mean()))
    return yy.mean() + ((F_gap - mu) / sd) @ beta


key = pd.read_parquet(R / "series" / "u15_key.parquet")
series = key[key.method == "linear"][["vessel", "gap", "window", "channel", "group"]]
rows = []
for v, sv in series.groupby("vessel"):
    names = man["vessels"][v]["channels"]
    W = np.load(D / f"{v}.npy", mmap_mode="r")
    grp = np.full(len(names), -1)
    for gi, pat in enumerate(KEY_GROUPS_U8.values()):
        for c, n in enumerate(names):
            if grp[c] < 0 and re.search(pat, n):
                grp[c] = gi
    ptag = {k: [i for i, n in enumerate(names) if re.search(p, n)] for k, p in PHYS.items()}
    for g, sg in sv.groupby("gap"):
        s0 = (L // 2 - g // 2) // 8 * 8; gap1 = np.zeros(L, bool); gap1[s0:s0 + g] = True
        for w, c, gname in zip(sg.window, sg.channel, sg.group):
            X = np.asarray(W[w], dtype=np.float64); O = np.isfinite(X)
            x = X[c]; vis = O[c] & ~gap1; truth = x[gap1]
            r = corr_rows(X, c, vis)
            hid = (grp == grp[c]) | (r >= R_TH); hid[c] = True
            cand = ~hid & O[:, gap1].all(1)
            xv = x[vis]; lo, hi = xv.min(), xv.max(); wd = hi - lo
            clip = lambda p: np.clip(p, lo - wd, hi + wd)
            lin = np.interp(np.arange(s0, s0 + g), [s0 - 1, s0 + g], [x[s0 - 1], x[s0 + g]])
            p10, _ = reg_fill(X, c, gap1, vis, cand, K)
            r2 = r.copy(); r2[~cand] = 0; top = np.argsort(-r2)[:K]; top = top[r2[top] > 0]
            feats = []
            for src, pw in TRANS.get(gname, {}).items():
                for i in ptag[src]:
                    if cand[i]:
                        for p in pw:
                            feats.append(np.sign(X[i]) * np.abs(X[i]) ** p if p < 1 else X[i] ** p)
            Fp = np.array(feats).T if feats else np.zeros((L, 0))
            Fr = X[top].T if len(top) else np.zeros((L, 0))
            preds = {"linear": lin, "ridge10_check": lin if p10 is None else clip(p10)}
            po = ridge(Fp[vis], x[vis], Fp[gap1]); preds["phys_only"] = lin if po is None else clip(po)
            Fb = np.c_[Fr, Fp]
            pb = ridge(Fb[vis], x[vis], Fb[gap1]); preds["phys_ridge"] = preds["ridge10_check"] if pb is None else clip(pb)
            for m, p in preds.items():
                rows.append({"vessel": v, "gap": g, "window": int(w), "channel": int(c), "group": gname, "method": m,
                             "mae_native": float(np.abs(p - truth).mean()), "n_phys": len(feats)})
    print(v, len(rows), flush=True)
P = pd.DataFrame(rows)
out = R / "r16"; out.mkdir(exist_ok=True); P.to_parquet(out / "physics.parquet", index=False)
both = pd.concat([key[key.method.isin(["linear", "ridge10", "chronos2_cov"])].assign(src="u15"),
                  P[P.method.isin(["ridge10_check", "phys_only", "phys_ridge"])].assign(src="r16")])
s = both.groupby(["group", "vessel", "method"]).mae_native.mean().unstack()
geo = lambda a, b: np.exp(np.log(s[a] / s[b]).groupby("group").mean())
T = pd.DataFrame({"n_phys_median": P[P.method == "linear"].groupby("group").n_phys.median(),
                  "ridge10/lin": geo("ridge10", "linear"), "check/lin": geo("ridge10_check", "linear"),
                  "phys_only/lin": geo("phys_only", "linear"), "phys_ridge/lin": geo("phys_ridge", "linear"),
                  "c2cov/lin": geo("chronos2_cov", "linear"), "phys_ridge/ridge10": geo("phys_ridge", "ridge10"),
                  "phys_ridge/c2cov": geo("phys_ridge", "chronos2_cov")})
T.round(3).to_csv(out / "physics_summary.csv")
print(T.round(3).to_string())
