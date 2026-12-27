"""R08X verdicts: seed repeats (M3), tuned small scratch control (M2), timing (M7).

    python explore/r08_verdict.py results_explore
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1]); S = R / "series"; X = R / "r08"


def ratio(df, a, b, sc):
    d = df[df.scenario == sc]
    m = d.groupby(["vessel", "method"]).err.mean().unstack()
    r = m[a] / m[b]
    return float(np.exp(np.log(r).mean())), int((r < 1).sum()), len(r), r


out = {}
saits = {"1012": pd.read_parquet(S / "u10_mean.parquet"), "2012": pd.read_parquet(X / "u10__svs_mean_s2012.parquet"),
         "3012": pd.read_parquet(X / "u10__svs_mean_s3012.parquet")}
lora = {"1212": pd.read_parquet(S / "u12.parquet"), "2212": pd.read_parquet(X / "u12__fm_s2212.parquet"),
        "3212": pd.read_parquet(X / "u12__fm_s3212.parquet")}
u14 = {"1414": pd.read_parquet(S / "u14.parquet"), "2414": pd.read_parquet(X / "u14__arch_vs_pretrain_s2414.parquet"),
       "3414": pd.read_parquet(X / "u14__arch_vs_pretrain_s3414.parquet")}
small = pd.read_parquet(X / "u14__arch_vs_pretrain_small.parquet")
rows = []
for sc in ("single", "hard"):
    for s, d in saits.items():
        g, nb, n, _ = ratio(d, "ridge5", "saits_fleet", sc); rows.append(("ridge5/saits_fleet", sc, s, g, nb, n))
    for s, d in lora.items():
        g, nb, n, _ = ratio(d, "chronos2_ft_cov", "chronos2_cov", sc); rows.append(("lora/c2cov", sc, s, g, nb, n))
    for s, d in u14.items():
        g, nb, n, _ = ratio(d, "chronos2_fullft_cov", "chronos2_cov", sc); rows.append(("fullft/c2cov", sc, s, g, nb, n))
        g, nb, n, _ = ratio(d, "chronos2_scratch_cov", "chronos2_cov", sc); rows.append(("scratch120M/c2cov", sc, s, g, nb, n))
        g, nb, n, _ = ratio(d, "chronos2_scratch_cov", "ridge5", sc); rows.append(("scratch120M/ridge5", sc, s, g, nb, n))
    for m in sorted(c for c in small.method.unique() if c.startswith("c2small")):
        g, nb, n, _ = ratio(small, m, "chronos2_cov", sc); rows.append(("small/c2cov", sc, m[-4:], g, nb, n))
        g, nb, n, _ = ratio(small, m, "ridge5", sc); rows.append(("small/ridge5", sc, m[-4:], g, nb, n))
T = pd.DataFrame(rows, columns=["comparison", "scenario", "seed", "ratio", "a_better", "n"])
T.to_csv(X / "r08_seeds.csv", index=False)
print(T.round(3).to_string(index=False))


def rng(c, sc):
    t = T[(T.comparison == c) & (T.scenario == sc)]
    return t.ratio.min(), t.ratio.max(), t


print("\nVerdicts")
ok = all((T[(T.comparison == "ridge5/saits_fleet") & T.seed.isin(["2012", "3012"])].a_better >= 6))
print("R08-1 ridge5 < saits_fleet on >=6/8, extra seeds, both scenarios:", "MET" if ok else "NOT MET")
lo = min(rng("lora/c2cov", s)[0] for s in ("single", "hard")); hi = max(rng("lora/c2cov", s)[1] for s in ("single", "hard"))
print(f"R08-2 LoRA ratio in [0.95,1.05], all seeds: {lo:.3f}-{hi:.3f}", "MET" if lo >= 0.95 and hi <= 1.05 else "NOT MET")
lo = min(rng("fullft/c2cov", s)[0] for s in ("single", "hard")); hi = max(rng("fullft/c2cov", s)[1] for s in ("single", "hard"))
print(f"R08-3 full FT ratio in [0.95,1.00], all seeds: {lo:.3f}-{hi:.3f}", "MET" if lo >= 0.95 and hi <= 1.00 else "NOT MET")
lo = min(rng("scratch120M/c2cov", s)[0] for s in ("single", "hard"))
print(f"R08-4 120M scratch ratio >= 1.20, all seeds: min {lo:.3f}", "MET" if lo >= 1.20 else "NOT MET")
t = T[(T.comparison == "small/c2cov") & (T.scenario == "hard")]
best = t.loc[t.ratio.idxmin()]
sm = small[small.scenario == "hard"].groupby(["vessel", "method"]).err.mean().unstack()
nv = int(((sm[f"c2small_scratch_s{best.seed}"] / sm.chronos2_cov) <= 1.05).sum())
print(f"R08-5 tuned small scratch (best seed {best.seed}, ratio {best.ratio:.3f}) <= 1.05 x c2cov on {nv}/8 vessels:",
      "MET (contradicts RQ3)" if nv >= 6 else "NOT MET")
print("\nsmall-scratch LR sweep (best validation loss):", json.loads((X / "small_sweep.json").read_text()))
print("\ntiming:", json.dumps(json.loads((X / "timing.json").read_text()), indent=1))
