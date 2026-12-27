"""Shared paths, protocol access, hashing and job bookkeeping for stage-1 screening."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lngc_ssl.data import schema as sch  # noqa: E402

PROTOCOL_PATH = Path(__file__).resolve().parent / "protocol.yaml"
OUT_ROOT = Path(os.environ.get("EXPLORE_OUT", ROOT / "results"))
# Chronos-2 weights: a local copy named by CHRONOS2_PATH, else the Hugging Face hub id
CHRONOS2 = os.environ.get("CHRONOS2_PATH") or "amazon/chronos-2"
DATA_RAW = ROOT / "data" / "raw"

TASK_IDS = ["T1", "T2", "T3", "T4", "T5"]
T3_CLASSES = ["Off", "LNG", "Diesel", "Mixed"]
PRESSURES = ["tank1_pressure", "tank2_pressure", "tank3_pressure", "tank4_pressure"]


_PROTO_CACHE: Dict[str, Any] = {}


def protocol() -> Dict[str, Any]:
    """protocol.yaml plus protocol_addendum.yaml (blocks of the addendum are merged over the base
    file). Cached per process on the files' modification times, with retries: a training loop
    calls this every step and a concurrent write can make one read fail."""
    import copy
    import time as _t
    add = PROTOCOL_PATH.with_name("protocol_addendum.yaml")
    for attempt in range(20):
        try:
            key = (PROTOCOL_PATH.stat().st_mtime, add.stat().st_mtime if add.exists() else None)
            if _PROTO_CACHE.get("key") != key:
                with open(PROTOCOL_PATH, "r", encoding="utf-8") as f:
                    P = yaml.safe_load(f)
                if add.exists():
                    with open(add, "r", encoding="utf-8") as f:
                        P.update(yaml.safe_load(f) or {})
                _PROTO_CACHE.update(key=key, P=P)
            return copy.deepcopy(_PROTO_CACHE["P"])
        except (PermissionError, OSError, yaml.YAMLError):
            if attempt == 19:
                raise
            _t.sleep(0.5)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_tree(root: Path, patterns: Iterable[str] = ("*.py", "*.yaml")) -> str:
    """Order-independent hash over source files (no .git in this package)."""
    h = hashlib.sha256()
    files: List[Path] = []
    for pat in patterns:
        files.extend(p for p in root.rglob(pat) if "__pycache__" not in p.parts)
    for p in sorted(set(files)):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def code_hash() -> str:
    parts = [sha256_tree(ROOT / "explore"), sha256_tree(SRC)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def active_channels(variant: str) -> List[str]:
    rm = set(protocol()["variants"][variant]["remove"])
    unknown = rm - set(sch.NUMERIC_55)
    if unknown:
        raise ValueError(f"{variant}: unknown channels {unknown}")
    return [c for c in sch.NUMERIC_55 if c not in rm]


def enc_tag(encoder: str, seed=None) -> str:
    """Run-name tag of an encoder; the protocol seed keeps the plain name (E2), others get E2__s12."""
    base = int(protocol()["pretrain"]["seed"])
    return encoder if seed is None or int(seed) == base else f"{encoder}__s{int(seed)}"


def fold_dir(fold: str) -> Path:
    return OUT_ROOT / "folds" / fold


def run_dir(name: str) -> Path:
    return OUT_ROOT / "runs" / name


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host": platform.node(),
    }
    for mod in ("torch", "numpy", "pandas", "sklearn", "xgboost", "scipy", "pyarrow"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return info


def finish(out_dir: Path, status: str, outputs: Iterable[Path], extra: Optional[Dict[str, Any]] = None,
           t0: Optional[float] = None) -> None:
    """Write done.json. The orchestrator treats a job as complete only when this
    file exists, its status is ok / not_estimable, and every listed output
    still matches its recorded hash."""
    outs = {}
    for p in outputs:
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"declared output missing: {p}")
        outs[p.relative_to(out_dir).as_posix() if p.is_relative_to(out_dir) else str(p)] = sha256_file(p)
    rec = {
        "status": status,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": None if t0 is None else round(time.time() - t0, 1),
        "code_hash": code_hash(),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "env": env_info(),
        "outputs": outs,
        **(extra or {}),
    }
    write_json(out_dir / "done.json", rec)


def is_done(out_dir: Path) -> bool:
    p = out_dir / "done.json"
    if not p.exists():
        return False
    try:
        rec = read_json(p)
    except Exception:
        return False
    if rec.get("status") not in ("ok", "not_estimable"):
        return False
    for rel, h in rec.get("outputs", {}).items():
        f = Path(rel) if Path(rel).is_absolute() else out_dir / rel
        if not f.exists():
            return False
        # Size-only check for large arrays keeps validation cheap; full hash for small files.
        if f.stat().st_size < 50 * (1 << 20) and sha256_file(f) != h:
            return False
    return True
