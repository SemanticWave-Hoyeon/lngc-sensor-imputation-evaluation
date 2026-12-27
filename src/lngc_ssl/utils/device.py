"""Device + dtype + autocast abstraction.

Targets:
  - Apple MPS (M4 / M-series Macs)
  - NVIDIA RTX 3090 (sm_86, Ampere) — bf16 + FA2 (Linux) or cuDNN (Windows)
  - NVIDIA RTX 5090 (sm_120, Blackwell) — bf16 + FA3 / cuDNN attention
  - CPU fallback

Modeling code never branches on device.type; instead it gets:
  - `device = pick_device()`
  - `dtype = pick_amp_dtype(device)`
  - `with autocast_ctx(device, dtype): ...`
  - `optim = AdamW(..., **fused_kwargs(device))`
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class DeviceInfo:
    type: str                       # "cuda" | "mps" | "cpu"
    name: str
    capability: Optional[str]       # "sm_86" / "sm_120" for CUDA, "mps" for MPS
    bf16_supported: bool
    fp16_supported: bool

    def __str__(self) -> str:
        cap = f" ({self.capability})" if self.capability else ""
        return f"{self.name}{cap}"


def pick_device(prefer: Optional[str] = None) -> torch.device:
    """Return the fastest available device. `prefer` can force one of
    {"cuda", "mps", "cpu"}; otherwise auto."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if prefer is not None and prefer not in ("auto",):
        # asked for something specific that isn't there → fall through to auto
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def device_info(device: Optional[torch.device] = None) -> DeviceInfo:
    device = device or pick_device()
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(0)
        cap = f"sm_{major}{minor}"
        return DeviceInfo(
            type="cuda", name=torch.cuda.get_device_name(0), capability=cap,
            bf16_supported=major >= 8,    # Ampere+
            fp16_supported=major >= 6,
        )
    if device.type == "mps":
        # Apple Silicon. PyTorch ≥2.1 supports MPS autocast in fp16.
        # bfloat16 is technically supported on recent Apple Silicon but several ops fall back
        # to fp32 — we conservatively report False so callers default to fp16.
        return DeviceInfo(
            type="mps", name="Apple MPS", capability="mps",
            bf16_supported=False, fp16_supported=True,
        )
    return DeviceInfo(
        type="cpu", name="cpu", capability=None,
        bf16_supported=False, fp16_supported=False,
    )


def pick_amp_dtype(device: torch.device, prefer: str = "auto") -> torch.dtype:
    """Pick an AMP dtype that is correct for this device.

    prefer: "auto" | "bf16" | "fp16" | "fp32"
    """
    info = device_info(device)
    if prefer == "fp32":
        return torch.float32
    if prefer == "bf16":
        if not info.bf16_supported:
            return torch.float16 if info.fp16_supported else torch.float32
        return torch.bfloat16
    if prefer == "fp16":
        return torch.float16 if info.fp16_supported else torch.float32
    # auto
    if info.bf16_supported:        # CUDA Ampere+, Hopper, Blackwell
        return torch.bfloat16
    if info.fp16_supported:        # MPS, older CUDA
        return torch.float16
    return torch.float32


def autocast_ctx(device: torch.device, dtype: torch.dtype):
    """Returns a context manager for AMP. nullcontext on CPU/fp32."""
    if dtype == torch.float32:
        return contextlib.nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    if device.type == "mps":
        # PyTorch ≥2.1 supports `device_type="mps"`; older fall back to nullcontext.
        try:
            return torch.amp.autocast(device_type="mps", dtype=dtype)
        except (RuntimeError, ValueError):
            return contextlib.nullcontext()
    return contextlib.nullcontext()


def grad_scaler_for(device: torch.device, dtype: torch.dtype) -> Optional["torch.amp.GradScaler"]:
    """fp16 on CUDA needs a GradScaler; bf16 / MPS / CPU do not."""
    if device.type == "cuda" and dtype == torch.float16:
        return torch.amp.GradScaler("cuda", enabled=True)
    return None


def fused_kwargs(device: torch.device) -> dict:
    """Pass to AdamW(...). CUDA supports fused; MPS/CPU don't."""
    if device.type == "cuda":
        return {"fused": True}
    return {}


def supports_pin_memory(device: torch.device) -> bool:
    return device.type == "cuda"


def supports_torch_compile(device: torch.device) -> bool:
    """torch.compile needs Triton on CUDA; MPS path is still experimental."""
    if device.type == "cuda":
        try:
            import triton  # noqa: F401
            return True
        except ImportError:
            return False
    return False


def to_device_kwargs(device: torch.device) -> dict:
    """Pass to .to(device, **). non_blocking only useful for CUDA pin_memory path."""
    if device.type == "cuda":
        return {"non_blocking": True}
    return {}


def log_device_setup(device: Optional[torch.device] = None,
                     dtype: Optional[torch.dtype] = None,
                     prefix: str = "[device]") -> None:
    device = device or pick_device()
    dtype = dtype or pick_amp_dtype(device)
    info = device_info(device)
    dtype_name = {
        torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"
    }.get(dtype, str(dtype))
    print(f"{prefix} device={info}  amp_dtype={dtype_name}  "
          f"fused_optim={'yes' if device.type == 'cuda' else 'no'}  "
          f"compile_ok={'yes' if supports_torch_compile(device) else 'no'}  "
          f"tf32={'yes' if device.type == 'cuda' and torch.backends.cuda.matmul.allow_tf32 else 'no'}")
