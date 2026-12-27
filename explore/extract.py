"""Frozen-encoder embeddings (192-d z_full) for every anchor of an encoder's fold.

Usage: python -m explore.extract --encoder E2 [--seed 12]
Output: runs/emb__E2[__s12]/emb.npy (float16, aligned with folds/<fold>/anchors.parquet rows)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .common import enc_tag, finish, protocol, run_dir, write_json
from .features import FoldData
from lngc_ssl.data import schema as sch
from lngc_ssl.models import build_model


def load_encoder(path: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model("m1", state["model_cfg"])
    sd = {k.replace("_orig_mod.", ""): v for k, v in state["model"].items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device)


def encoder_path(encoder: str, seed=None) -> Path:
    return run_dir(f"pt__{enc_tag(encoder, seed)}") / "encoder.pt"


def emb_path(encoder: str, seed=None) -> Path:
    return run_dir(f"emb__{enc_tag(encoder, seed)}") / "emb.npy"


def encoder_channels(encoder: str, seed=None):
    return torch.load(encoder_path(encoder, seed), map_location="cpu", weights_only=False)["channels"]


@torch.no_grad()
def embed_arrays(model, x: np.ndarray, miss: np.ndarray, sval: np.ndarray, channels, device,
                 batch: int = 4096) -> np.ndarray:
    model.eval()
    sids = torch.tensor([sch.SENSOR_NAME_TO_ID[c] for c in channels], device=device)
    out = np.empty((len(x), 192), np.float32)
    for b in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[b:b + batch])).to(device)
        mb = torch.from_numpy(np.ascontiguousarray(miss[b:b + batch])).to(device)
        vb = torch.from_numpy(np.ascontiguousarray(sval[b:b + batch])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            zc, zx = model.encode(xb, sids.expand(len(xb), -1), mb, vb)
        out[b:b + len(xb)] = torch.cat([zc, zx], -1).float().cpu().numpy()
    return out


def embed_rows(model, fd: FoldData, rows: np.ndarray, channels, device) -> np.ndarray:
    out = np.empty((len(rows), 192), np.float16)
    for s in range(0, len(rows), 200_000):
        r = rows[s:s + 200_000]
        x, miss, sval = fd.windows(r, channels)
        out[s:s + len(r)] = embed_arrays(model, x, miss, sval, channels, device).astype(np.float16)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold = protocol()["encoders"][a.encoder]["fold"]
    src = encoder_path(a.encoder, a.seed)
    channels = encoder_channels(a.encoder, a.seed)
    out = emb_path(a.encoder, a.seed).parent
    out.mkdir(parents=True, exist_ok=True)
    fd = FoldData(fold)
    model = load_encoder(src, dev)
    Z = embed_rows(model, fd, np.arange(len(fd.anchors)), channels, dev)
    if not np.isfinite(Z.astype(np.float32)).all():
        raise RuntimeError("non-finite embeddings")
    np.save(out / "emb.npy", Z)
    write_json(out / "emb_info.json", {"encoder": a.encoder, "seed": a.seed, "fold": fold, "checkpoint": str(src),
                                       "channels": channels, "n": int(len(Z))})
    finish(out, "ok", [out / "emb.npy", out / "emb_info.json"], t0=t0)


if __name__ == "__main__":
    main()
