"""Write random arrays in the input layout expected by the imputation scripts, so that the pipeline can be
exercised without vessel data.

The arrays come from a random number generator alone: smoothed random walks, a few of them mixed so that some
tags are correlated. They are not derived from any vessel data and are not representative of them; results
obtained on them have no meaning beyond showing that the code runs.

    python -m explore.make_toy_input --out data/toy_windows [--vessels 2 --windows 40 --tags 60]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

L = 512
NAMED = ["/Navigation/GPS1/Sog", "/Engine/MainEngine1/Shaft/Power", "/Engine/MainEngine1/Shaft/Torque",
         "/Engine/MainEngine1/Shaft/Speed", "/Engine/MainEngine1/FuelGas/Flow/MassFlow",
         "/Engine/GeneratorEngine1/Power"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--vessels", type=int, default=2)
    ap.add_argument("--windows", type=int, default=40); ap.add_argument("--tags", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    names = NAMED + [f"/Toy/Tag{i:03d}" for i in range(a.tags - len(NAMED))]
    man = {"L": L, "source": "random numbers (make_toy_input.py)", "vessels": {}}
    for v in range(a.vessels):
        vessel = f"Toy-{v + 1}"
        for suffix, n in (("", a.windows), ("_train", a.windows)):
            base = np.cumsum(rng.normal(size=(n, 8, L)), axis=2)                    # eight latent random walks
            mix = rng.normal(size=(a.tags, 8)) * (rng.random((a.tags, 8)) < 0.3)   # sparse mixing: correlated tags
            W = np.einsum("tk,nkl->ntl", mix, base) + rng.normal(scale=0.5, size=(n, a.tags, L))
            W = W * rng.uniform(1, 50, size=(1, a.tags, 1)) + rng.uniform(100, 5000, size=(1, a.tags, 1))
            W[rng.random(W.shape) < 0.002] = np.nan                                 # isolated missing values
            np.save(out / f"{vessel}{suffix}.npy", W.astype(np.float32))
        man["vessels"][vessel] = {"fleet": "beta" if v % 2 == 0 else "gamma", "channels": names[:a.tags]}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"wrote {a.vessels} toy vessels with {a.windows} windows of {a.tags} tags to {out}")


if __name__ == "__main__":
    main()
