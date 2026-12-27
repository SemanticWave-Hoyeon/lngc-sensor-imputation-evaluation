"""SDPA attention backend probe + preferred-kernel context.

PyTorch's `F.scaled_dot_product_attention` auto-routes to the fastest backend
based on (device, dtype, head_dim, contiguity):

  - CUDA Ampere+ (sm_80+) bf16/fp16, head_dim≤256: **FlashAttention 2**
  - CUDA Hopper (sm_90) / Blackwell (sm_120) with PyTorch ≥2.6: **FA3 / cuDNN**
  - CUDA mem_efficient: xFormers-style, fallback when FA unavailable
  - MPS: Metal-accelerated math kernel (no FA on Apple silicon yet)
  - CPU / fp32: plain math

This module probes which backends actually work on the active hardware at the
shapes we care about, and exposes a context manager that prefers the fastest
available backend for the model forward.
"""
from __future__ import annotations

import os
import warnings
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import torch

from .device import device_info, pick_device


def prefer_cuda_toolkit_path(version: str = "v12.8") -> Optional[str]:
    """Prefer a locally installed CUDA Toolkit path for subprocesses/builds.

    Runtime kernels mostly use PyTorch's bundled CUDA libraries, but Windows
    extension builds and DLL discovery can still be sensitive to PATH order.
    This is intentionally best-effort and harmless on machines without CUDA.
    """
    if os.name != "nt":
        return None
    env_key = f"CUDA_PATH_{version.replace('v', '').replace('.', '_')}"
    candidates = []
    if os.environ.get(env_key):
        candidates.append(Path(os.environ[env_key]))
    candidates.append(Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA") / version)
    if os.environ.get("CUDA_PATH"):
        candidates.append(Path(os.environ["CUDA_PATH"]))

    for root in candidates:
        bin_dir = root / "bin"
        nvcc = bin_dir / "nvcc.exe"
        if not nvcc.exists():
            continue
        paths = os.environ.get("PATH", "").split(os.pathsep)
        bin_s = str(bin_dir)
        if bin_s not in paths:
            os.environ["PATH"] = bin_s + os.pathsep + os.environ.get("PATH", "")
        os.environ["CUDA_HOME"] = str(root)
        os.environ["CUDA_PATH"] = str(root)
        try:
            os.add_dll_directory(str(bin_dir))
            lib_dir = root / "lib" / "x64"
            if lib_dir.exists():
                os.add_dll_directory(str(lib_dir))
        except (AttributeError, OSError):
            pass
        return str(root)
    return None


@lru_cache(maxsize=1)
def flash_attn_package_status() -> Dict[str, object]:
    prefer_cuda_toolkit_path("v12.8")
    if not torch.cuda.is_available():
        return {"available": False, "version": None, "reason": "cuda unavailable"}
    try:
        import flash_attn  # type: ignore
        from flash_attn import (  # noqa: F401
            flash_attn_func,
            flash_attn_varlen_func,
            flash_attn_varlen_qkvpacked_func,
        )
        from flash_attn.bert_padding import pad_input, unpad_input  # noqa: F401
        return {
            "available": True,
            "version": getattr(flash_attn, "__version__", "unknown"),
            "reason": "",
        }
    except Exception as e:  # pragma: no cover - depends on local CUDA install
        return {"available": False, "version": None, "reason": f"{type(e).__name__}: {e}"}


def _can_use_flash_attn_package(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if not flash_attn_package_status().get("available", False):
        return False
    if q.device.type != "cuda" or k.device.type != "cuda" or v.device.type != "cuda":
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if q.shape[-1] > 256 or k.shape[-1] != q.shape[-1] or v.shape[-1] != q.shape[-1]:
        return False
    return True


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    key_padding_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> Optional[torch.Tensor]:
    """External flash-attn package wrapper.

    Args:
        q/k/v: [B, H, S, Dh] tensors.
        key_padding_mask: [B, S_k] bool, True means ignore. If present, varlen
            kernels are used so invalid key tokens do not participate.

    Returns:
        [B, H, S_q, Dh] on success, or None so callers can fall back to SDPA.
    """
    if not _can_use_flash_attn_package(q, k, v):
        return None
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func, flash_attn_varlen_qkvpacked_func
        from flash_attn.bert_padding import pad_input, unpad_input

        q_t = q.transpose(1, 2).contiguous()  # [B, S_q, H, Dh]
        k_t = k.transpose(1, 2).contiguous()  # [B, S_k, H, Dh]
        v_t = v.transpose(1, 2).contiguous()
        B, S_q = q_t.shape[:2]
        S_k = k_t.shape[1]

        if key_padding_mask is None:
            out = flash_attn_func(
                q_t, k_t, v_t,
                dropout_p=float(dropout_p),
                causal=bool(is_causal),
            )
            return out.transpose(1, 2).contiguous()

        valid_k = (~key_padding_mask).to(torch.bool)
        if S_q == S_k:
            qkv = torch.stack([q_t, k_t, v_t], dim=2).contiguous()  # [B, S, 3, H, Dh]
            qkv_unpad, indices, cu_seqlens, max_seqlen, _ = unpad_input(qkv, valid_k)
            out_unpad = flash_attn_varlen_qkvpacked_func(
                qkv_unpad,
                cu_seqlens,
                max_seqlen,
                dropout_p=float(dropout_p),
                causal=bool(is_causal),
            )
            out = pad_input(out_unpad, indices, B, S_q)
            return out.transpose(1, 2).contiguous()

        q_mask = torch.ones((B, S_q), dtype=torch.bool, device=q.device)
        q_unpad, q_indices, cu_q, max_q, _ = unpad_input(q_t, q_mask)
        k_unpad, _, cu_k, max_k, _ = unpad_input(k_t, valid_k)
        v_unpad, _, _, _, _ = unpad_input(v_t, valid_k)
        out_unpad = flash_attn_varlen_func(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_q,
            cu_k,
            max_q,
            max_k,
            dropout_p=float(dropout_p),
            causal=bool(is_causal),
        )
        out = pad_input(out_unpad, q_indices, B, S_q)
        return out.transpose(1, 2).contiguous()
    except Exception:
        return None


def _try_backend(name: str, dtype: torch.dtype, head_dim: int) -> bool:
    """Run a tiny SDPA call restricted to one backend on the active device.
    Returns True iff it succeeds."""
    device = pick_device()
    if device.type == "cpu" and name != "math":
        return False
    if device.type == "mps":
        # MPS only has the math backend exposed via SDPA.
        return name == "math"
    # CUDA path: try the new sdpa_kernel API first, fall back to legacy.
    B, H, S = 2, 4, 16
    q = torch.randn(B, H, S, head_dim, device=device, dtype=dtype)
    k = torch.randn(B, H, S, head_dim, device=device, dtype=dtype)
    v = torch.randn(B, H, S, head_dim, device=device, dtype=dtype)
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel  # PyTorch ≥2.5
        backend_map = {
            "flash":         SDPBackend.FLASH_ATTENTION,
            "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
            "math":          SDPBackend.MATH,
            "cudnn":         getattr(SDPBackend, "CUDNN_ATTENTION", None),
        }
        b = backend_map.get(name)
        if b is None:
            return False
        with warnings.catch_warnings(), sdpa_kernel(b):
            warnings.simplefilter("ignore")
            torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        return True
    except (ImportError, AttributeError):
        pass
    except (RuntimeError, NotImplementedError):
        return False
    try:
        kwargs = {
            "enable_flash": name == "flash",
            "enable_mem_efficient": name == "mem_efficient",
            "enable_math": name == "math",
        }
        with warnings.catch_warnings(), torch.backends.cuda.sdp_kernel(**kwargs):  # type: ignore[attr-defined]
            warnings.simplefilter("ignore")
            torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        return True
    except (AttributeError, RuntimeError, NotImplementedError):
        return False


def probe_sdp_backends(
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 64,
) -> Dict[str, bool]:
    device = pick_device()
    if device.type == "mps":
        return {"flash": False, "mem_efficient": False, "math": True, "cudnn": False}
    if device.type == "cpu":
        return {"flash": False, "mem_efficient": False, "math": True, "cudnn": False}
    return {n: _try_backend(n, dtype, head_dim) for n in ("flash", "mem_efficient", "math", "cudnn")}


def preferred_backend(probed: Dict[str, bool]) -> str:
    """flash > cudnn > mem_efficient > math."""
    for n in ("flash", "cudnn", "mem_efficient", "math"):
        if probed.get(n, False):
            return n
    return "math"


@contextmanager
def prefer_flash_sdp(probed: Optional[Dict[str, bool]] = None):
    """Forces SDPA to use the fastest available kernel for the active device."""
    if probed is None:
        probed = probe_sdp_backends()
    device = pick_device()
    if device.type == "mps":
        # MPS uses its own Metal SDPA — no kernel switching needed.
        yield
        return
    if device.type == "cpu":
        yield
        return
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        backends = []
        if probed.get("flash"):
            backends.append(SDPBackend.FLASH_ATTENTION)
        if probed.get("cudnn") and hasattr(SDPBackend, "CUDNN_ATTENTION"):
            backends.append(SDPBackend.CUDNN_ATTENTION)
        if probed.get("mem_efficient"):
            backends.append(SDPBackend.EFFICIENT_ATTENTION)
        backends.append(SDPBackend.MATH)
        with sdpa_kernel(backends):
            yield
        return
    except (ImportError, AttributeError):
        pass
    try:
        kwargs = {
            "enable_flash": bool(probed.get("flash")),
            "enable_mem_efficient": True,
            "enable_math": True,
        }
        with torch.backends.cuda.sdp_kernel(**kwargs):  # type: ignore[attr-defined]
            yield
    except AttributeError:
        yield  # very old PyTorch — let dispatcher decide


def log_attention_setup(
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 64,
    prefix: str = "[attn]",
) -> Dict[str, bool]:
    """One-line GPU + backend report. Returns the probe dict."""
    info = device_info()
    dtype_name = {torch.bfloat16: "bf16", torch.float16: "fp16",
                  torch.float32: "fp32"}.get(dtype, str(dtype))
    print(f"{prefix} device={info}  {dtype_name}  head_dim={head_dim}")
    probed = probe_sdp_backends(dtype=dtype, head_dim=head_dim)
    ok = [n for n, v in probed.items() if v]
    pref = preferred_backend(probed)
    print(f"{prefix} backends OK: {', '.join(ok) if ok else '(math fallback)'}   prefers: {pref}")
    fa = flash_attn_package_status()
    if fa.get("available"):
        print(f"{prefix} flash-attn package OK: v{fa.get('version')}   direct_kernel=yes")
    else:
        print(f"{prefix} flash-attn package unavailable: {fa.get('reason')}")
    return probed
