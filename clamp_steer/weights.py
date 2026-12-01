"""Zero-dependency GGUF (v2/v3) and Safetensors multi-shard tensor reader.

Supports local checkpoints AND zero-download HTTP Range streaming directly from
Hugging Face (`hf://org/repo`, `hf://org/repo/file.gguf`, or `https://...`).

Supported tensor dtypes (pure Python stdlib + NumPy):
  - Uncompressed / half: F32, F16, BF16
  - Legacy GGML quants:  Q4_0, Q5_0, Q8_0
  - K-quants:            Q4_K, Q5_K, Q6_K

All 2D weight matrices are returned in standard row-major `(out_dim, in_dim)`
float32 layout for both GGUF and Safetensors so residual-writing projections
always have shape `(d_model, d_in)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import struct
import time
from typing import BinaryIO
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

GGUF_MAGIC = b"GGUF"

# GGML tensor types supported for weight-diff SVD
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q5_0: "Q5_0",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_BF16: "BF16",
}

SUPPORTED_DTYPES: frozenset[str] = frozenset(GGML_TYPE_NAMES.values())

# GGUF metadata value type IDs
_GGUF_META_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.(gguf|safetensors)$")


# ---------------------------------------------------------------------------
# Pure-NumPy GGML dequantizers (bit-exact with upstream llama.cpp ggml-quants.c)
# ---------------------------------------------------------------------------


def dequantize_bf16(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def quantize_bf16(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> BF16 raw bytes."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def dequantize_q4_0(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q4_0 blocks (18 bytes per 32 elements: f16 d + 16 packed nibbles)."""
    n_elems = int(np.prod(shape))
    if n_elems % 32 != 0:
        raise ValueError(f"Q4_0 element count {n_elems} is not divisible by 32 (shape={shape})")
    n_blocks = n_elems // 32
    expected = n_blocks * 18
    if len(raw) != expected:
        raise ValueError(f"Q4_0 byte size mismatch: got {len(raw)}, expected {expected}")
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 18)
    d = np.ascontiguousarray(u8[:, :2]).view("<f2").astype(np.float32)  # (B, 1)
    qs = u8[:, 2:]  # (B, 16)
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    q = np.concatenate([lo, hi], axis=1).astype(np.float32)
    return (q * d).reshape(shape)


def dequantize_q5_0(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q5_0 blocks (22 bytes per 32 elements: f16 d + u32 qh + 16 nibbles)."""
    n_elems = int(np.prod(shape))
    if n_elems % 32 != 0:
        raise ValueError(f"Q5_0 element count {n_elems} is not divisible by 32 (shape={shape})")
    n_blocks = n_elems // 32
    expected = n_blocks * 22
    if len(raw) != expected:
        raise ValueError(f"Q5_0 byte size mismatch: got {len(raw)}, expected {expected}")
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 22)
    d = np.ascontiguousarray(u8[:, :2]).view("<f2").astype(np.float32)  # (B, 1)
    qh = np.ascontiguousarray(u8[:, 2:6]).view("<u4")  # (B, 1)
    qs = u8[:, 6:]  # (B, 16)
    shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
    shifts_hi = shifts_lo + np.uint32(16)
    xh_0 = (((qh >> shifts_lo) & np.uint32(1)) << np.uint32(4)).astype(np.int32)
    xh_1 = (((qh >> shifts_hi) & np.uint32(1)) << np.uint32(4)).astype(np.int32)
    lo = ((qs & 0x0F).astype(np.int32) | xh_0) - 16
    hi = ((qs >> 4).astype(np.int32) | xh_1) - 16
    q = np.concatenate([lo, hi], axis=1).astype(np.float32)
    return (q * d).reshape(shape)


def dequantize_q8_0(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q8_0 blocks (34 bytes per 32 elements: f16 scale + 32 int8)."""
    n_elems = int(np.prod(shape))
    if n_elems % 32 != 0:
        raise ValueError(f"Q8_0 element count {n_elems} is not divisible by 32 (shape={shape})")
    n_blocks = n_elems // 32
    expected = n_blocks * 34
    if len(raw) != expected:
        raise ValueError(f"Q8_0 byte size mismatch: got {len(raw)}, expected {expected}")
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales = np.ascontiguousarray(u8[:, :2]).view("<f2").astype(np.float32)  # (B, 1)
    qs = u8[:, 2:].view(np.int8).astype(np.float32)  # (B, 32)
    return (qs * scales).reshape(shape)


def _unpack_k4_scales_mins(scales_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 8 6-bit scales and 8 6-bit mins from 12 bytes (exact `get_scale_min_k4`)."""
    # scales_u8: (B, 12) uint8 -> returns (sc, m) each (B, 8) uint8
    n_blocks = scales_u8.shape[0]
    sc = np.empty((n_blocks, 8), dtype=np.uint8)
    m = np.empty((n_blocks, 8), dtype=np.uint8)
    sc[:, 0:4] = scales_u8[:, 0:4] & 0x3F
    m[:, 0:4] = scales_u8[:, 4:8] & 0x3F
    sc[:, 4:8] = (scales_u8[:, 8:12] & 0x0F) | ((scales_u8[:, 0:4] >> 6) << 4)
    m[:, 4:8] = (scales_u8[:, 8:12] >> 4) | ((scales_u8[:, 4:8] >> 6) << 4)
    return sc, m


def dequantize_q4_k(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q4_K super-blocks (144 bytes per 256 elements)."""
    n_elems = int(np.prod(shape))
    if n_elems % 256 != 0:
        raise ValueError(f"Q4_K element count {n_elems} is not divisible by 256 (shape={shape})")
    n_blocks = n_elems // 256
    expected = n_blocks * 144
    if len(raw) != expected:
        raise ValueError(f"Q4_K byte size mismatch: got {len(raw)}, expected {expected}")
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
    d = np.ascontiguousarray(u8[:, 0:2]).view("<f2").astype(np.float32)     # (B, 1)
    dmin = np.ascontiguousarray(u8[:, 2:4]).view("<f2").astype(np.float32)  # (B, 1)
    sc, m = _unpack_k4_scales_mins(u8[:, 4:16])
    d_sub = d * sc.astype(np.float32)        # (B, 8)
    m_sub = dmin * m.astype(np.float32)      # (B, 8)

    qs = u8[:, 16:144].reshape(n_blocks, 4, 32)
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    q = np.stack([lo, hi], axis=2).reshape(n_blocks, 8, 32)
    out = q * d_sub[:, :, None] - m_sub[:, :, None]
    return out.reshape(shape)


def dequantize_q5_k(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q5_K super-blocks (176 bytes per 256 elements)."""
    n_elems = int(np.prod(shape))
    if n_elems % 256 != 0:
        raise ValueError(f"Q5_K element count {n_elems} is not divisible by 256 (shape={shape})")
    n_blocks = n_elems // 256
    expected = n_blocks * 176
    if len(raw) != expected:
        raise ValueError(f"Q5_K byte size mismatch: got {len(raw)}, expected {expected}")
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 176)
    d = np.ascontiguousarray(u8[:, 0:2]).view("<f2").astype(np.float32)     # (B, 1)
    dmin = np.ascontiguousarray(u8[:, 2:4]).view("<f2").astype(np.float32)  # (B, 1)
    sc, m = _unpack_k4_scales_mins(u8[:, 4:16])
    d_sub = d * sc.astype(np.float32)        # (B, 8)
    m_sub = dmin * m.astype(np.float32)      # (B, 8)

    qh = u8[:, 16:48]                        # (B, 32)
    qs = u8[:, 48:176].reshape(n_blocks, 4, 32)
    lo = qs & 0x0F
    hi = qs >> 4
    q_low4 = np.stack([lo, hi], axis=2).reshape(n_blocks, 8, 32)
    shifts = np.arange(8, dtype=np.uint8)[None, :, None]
    hbits = ((qh[:, None, :] >> shifts) & np.uint8(1)) << np.uint8(4)
    q = (q_low4 + hbits).astype(np.float32)
    out = q * d_sub[:, :, None] - m_sub[:, :, None]
    return out.reshape(shape)


def dequantize_q6_k(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q6_K super-blocks (210 bytes per 256 elements)."""
    n_elems = int(np.prod(shape))
    if n_elems % 256 != 0:
        raise ValueError(f"Q6_K element count {n_elems} is not divisible by 256 (shape={shape})")
    n_blocks = n_elems // 256
    expected = n_blocks * 210
    if len(raw) != expected:
        raise ValueError(f"Q6_K byte size mismatch: got {len(raw)}, expected {expected}")
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
    ql = u8[:, 0:128].reshape(n_blocks, 2, 64)
    qh = u8[:, 128:192].reshape(n_blocks, 2, 32)
    sc = u8[:, 192:208].view(np.int8).astype(np.float32).reshape(n_blocks, 2, 8)
    d = np.ascontiguousarray(u8[:, 208:210]).view("<f2").astype(np.float32)  # (B, 1)

    ql_0 = ql[:, :, 0:32]
    ql_1 = ql[:, :, 32:64]
    q1 = ((ql_0 & 0x0F) | (((qh >> 0) & 0x03) << 4)).astype(np.int32) - 32
    q2 = ((ql_1 & 0x0F) | (((qh >> 2) & 0x03) << 4)).astype(np.int32) - 32
    q3 = ((ql_0 >> 4) | (((qh >> 4) & 0x03) << 4)).astype(np.int32) - 32
    q4 = ((ql_1 >> 4) | (((qh >> 6) & 0x03) << 4)).astype(np.int32) - 32

    q = np.concatenate([q1, q2, q3, q4], axis=2).astype(np.float32)  # (B, 2, 128)
    sc_exp = np.repeat(sc, 16, axis=2)                                # (B, 2, 128)
    out = (q * sc_exp) * d[:, :, None]
    return out.reshape(shape)


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize float32 array to GGML Q8_0 raw bytes (34 bytes per 32 elements)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if f32.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {f32.size}")
    blocks = f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales_f32 = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    scales_f16 = scales_f32.astype("<f2")
    scales_eff = scales_f16.astype(np.float32)
    inv_scale = np.where(scales_eff > 0.0, 1.0 / scales_eff, 0.0)
    qs = np.clip(np.rint(blocks * inv_scale), -127, 127).astype(np.int8)

    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q4_k(arr: np.ndarray) -> bytes:
    """Simple symmetric-per-subblock float32 -> GGML Q4_K encoder (144 B / 256 elems, for tests)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if f32.size % 256 != 0:
        raise ValueError(f"Q4_K requires element count divisible by 256, got {f32.size}")
    n_blocks = f32.size // 256
    blocks = f32.reshape(n_blocks, 8, 32)
    bmin = np.minimum(np.min(blocks, axis=2), 0.0)  # (B, 8) <= 0
    bmax = np.maximum(np.max(blocks, axis=2), 0.0)  # (B, 8) >= 0
    span = np.maximum(bmax - bmin, 1e-8)
    raw_sc = span / 15.0  # (B, 8)
    raw_m = -bmin         # (B, 8) >= 0

    d_f16 = (np.max(raw_sc, axis=1, keepdims=True) / 63.0).astype("<f2")
    dmin_f16 = (np.max(raw_m, axis=1, keepdims=True) / 63.0).astype("<f2")
    d_eff = d_f16.astype(np.float32)
    dmin_eff = dmin_f16.astype(np.float32)

    sc_q = np.clip(np.rint(np.where(d_eff > 0, raw_sc / d_eff, 0.0)), 0, 63).astype(np.uint8)
    m_q = np.clip(np.rint(np.where(dmin_eff > 0, raw_m / dmin_eff, 0.0)), 0, 63).astype(np.uint8)

    scales_packed = np.zeros((n_blocks, 12), dtype=np.uint8)
    scales_packed[:, 0:4] = (sc_q[:, 0:4] & 0x3F) | ((sc_q[:, 4:8] >> 4) << 6)
    scales_packed[:, 4:8] = (m_q[:, 0:4] & 0x3F) | ((m_q[:, 4:8] >> 4) << 6)
    scales_packed[:, 8:12] = (sc_q[:, 4:8] & 0x0F) | ((m_q[:, 4:8] & 0x0F) << 4)

    d_sub = (d_eff * sc_q.astype(np.float32))[:, :, None]
    m_sub = (dmin_eff * m_q.astype(np.float32))[:, :, None]
    q = np.clip(np.rint(np.where(d_sub > 0, (blocks + m_sub) / d_sub, 0.0)), 0, 15).astype(np.uint8)
    q4 = q.reshape(n_blocks, 4, 2, 32)
    qs = (q4[:, :, 0, :] | (q4[:, :, 1, :] << 4)).reshape(n_blocks, 128)

    out = np.empty((n_blocks, 144), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = dmin_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:16] = scales_packed
    out[:, 16:144] = qs
    return out.tobytes()


def quantize_q6_k(arr: np.ndarray) -> bytes:
    """Simple float32 -> GGML Q6_K encoder (210 B / 256 elems, for tests)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if f32.size % 256 != 0:
        raise ValueError(f"Q6_K requires element count divisible by 256, got {f32.size}")
    n_blocks = f32.size // 256
    blocks = f32.reshape(n_blocks, 16, 16)
    sub_amax = np.max(np.abs(blocks), axis=2)  # (B, 16)
    raw_sc = sub_amax / 31.0
    d_f16 = (np.max(raw_sc, axis=1, keepdims=True) / 127.0).astype("<f2")
    d_eff = d_f16.astype(np.float32)
    sc_q = np.clip(np.rint(np.where(d_eff > 0, raw_sc / d_eff, 0.0)), -127, 127).astype(np.int8)

    eff_scale = (d_eff * sc_q.astype(np.float32))[:, :, None]
    q = np.clip(np.rint(np.where(eff_scale != 0, blocks / eff_scale, 0.0)), -32, 31).astype(np.int32) + 32
    q_u8 = q.astype(np.uint8).reshape(n_blocks, 2, 4, 32)  # 2 halves x (q1,q2,q3,q4) x 32

    ql = np.empty((n_blocks, 2, 64), dtype=np.uint8)
    ql[:, :, 0:32] = (q_u8[:, :, 0, :] & 0x0F) | ((q_u8[:, :, 2, :] & 0x0F) << 4)
    ql[:, :, 32:64] = (q_u8[:, :, 1, :] & 0x0F) | ((q_u8[:, :, 3, :] & 0x0F) << 4)
    qh = (
        ((q_u8[:, :, 0, :] >> 4) & 0x03)
        | (((q_u8[:, :, 1, :] >> 4) & 0x03) << 2)
        | (((q_u8[:, :, 2, :] >> 4) & 0x03) << 4)
        | (((q_u8[:, :, 3, :] >> 4) & 0x03) << 6)
    )

    out = np.empty((n_blocks, 210), dtype=np.uint8)
    out[:, 0:128] = ql.reshape(n_blocks, 128)
    out[:, 128:192] = qh.reshape(n_blocks, 64)
    out[:, 192:208] = sc_q.view(np.uint8)
    out[:, 208:210] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    return out.tobytes()


def _tensor_nbytes(dtype: str, shape: tuple[int, ...]) -> int:
    n_elems = int(np.prod(shape))
    if dtype == "F32":
        return 4 * n_elems
    if dtype in ("F16", "BF16"):
        return 2 * n_elems
    if dtype == "Q4_0":
        if n_elems % 32 != 0:
            raise ValueError(f"Q4_0 shape {shape} not divisible by 32")
        return (n_elems // 32) * 18
    if dtype == "Q5_0":
        if n_elems % 32 != 0:
            raise ValueError(f"Q5_0 shape {shape} not divisible by 32")
        return (n_elems // 32) * 22
    if dtype == "Q8_0":
        if n_elems % 32 != 0:
            raise ValueError(f"Q8_0 shape {shape} not divisible by 32")
        return (n_elems // 32) * 34
    if dtype == "Q4_K":
        if n_elems % 256 != 0:
            raise ValueError(f"Q4_K shape {shape} not divisible by 256")
        return (n_elems // 256) * 144
    if dtype == "Q5_K":
        if n_elems % 256 != 0:
            raise ValueError(f"Q5_K shape {shape} not divisible by 256")
        return (n_elems // 256) * 176
    if dtype == "Q6_K":
        if n_elems % 256 != 0:
            raise ValueError(f"Q6_K shape {shape} not divisible by 256")
        return (n_elems // 256) * 210
    raise ValueError(f"unsupported dtype {dtype!r}")


def _dequantize_raw(dtype: str, raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    if dtype == "BF16":
        return dequantize_bf16(raw, shape)
    if dtype == "Q4_0":
        return dequantize_q4_0(raw, shape)
    if dtype == "Q5_0":
        return dequantize_q5_0(raw, shape)
    if dtype == "Q8_0":
        return dequantize_q8_0(raw, shape)
    if dtype == "Q4_K":
        return dequantize_q4_k(raw, shape)
    if dtype == "Q5_K":
        return dequantize_q5_k(raw, shape)
    if dtype == "Q6_K":
        return dequantize_q6_k(raw, shape)
    raise NotImplementedError(
        f"unsupported dtype {dtype!r}; supported dtypes are {sorted(SUPPORTED_DTYPES)}"
    )


# ---------------------------------------------------------------------------
# Zero-download HTTP Range reader (stdlib-only, supports Hugging Face redirects)
# ---------------------------------------------------------------------------


def _get_hf_token(explicit_token: str | None = None) -> str | None:
    if explicit_token:
        return explicit_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    for tok_path in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ):
        if tok_path.is_file():
            tok = tok_path.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


class _AuthStrippingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve Range headers on redirect while stripping Authorization off-origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).netloc
        new_host = urllib.parse.urlparse(new_req.full_url).netloc
        if old_host != new_host:
            new_req.remove_header("Authorization")
            new_req.remove_header("authorization")
        return new_req


_HTTP_OPENER = urllib.request.build_opener(_AuthStrippingRedirectHandler())


def _is_remote_source(source: str | Path) -> bool:
    s = str(source)
    return s.startswith(("http://", "https://", "hf://"))


class HTTPRangeClient:
    """Range-capable HTTP client for streaming checkpoint headers and single tensors."""

    def __init__(
        self,
        url: str,
        token: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
    ):
        self.url = url
        self.resolved_url: str | None = None
        self.token = token
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.content_length: int | None = None
        self.bytes_fetched: int = 0
        self.http_requests: int = 0

    def _headers(self, target_url: str, byte_range: tuple[int, int] | None = None) -> dict[str, str]:
        hdrs = {"User-Agent": "clamp-steer/0.2"}
        if byte_range is not None:
            hdrs["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        host = urllib.parse.urlparse(target_url).netloc
        if self.token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
            hdrs["Authorization"] = f"Bearer {self.token}"
        return hdrs

    def fetch_range(self, start: int, length: int) -> bytes:
        """Fetch exact byte span `[start, start + length)` using HTTP `Range:`."""
        if length <= 0:
            return b""
        end = start + length - 1
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            target = self.resolved_url or self.url
            req = urllib.request.Request(
                target,
                headers=self._headers(target, (start, end)),
                method="GET",
            )
            try:
                with _HTTP_OPENER.open(req, timeout=self.timeout_s) as resp:
                    status = getattr(resp, "status", 200)
                    final_url = resp.geturl()
                    if final_url and final_url != self.url:
                        self.resolved_url = final_url
                    cr = resp.headers.get("Content-Range")
                    if cr and "/" in cr:
                        total_s = cr.rsplit("/", 1)[1].strip()
                        if total_s.isdigit():
                            self.content_length = int(total_s)
                    elif status == 200:
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            self.content_length = int(cl)
                    data = resp.read()
                self.http_requests += 1
                self.bytes_fetched += len(data)
                if status == 200 and len(data) > length:
                    # Server ignored Range header; slice requested span safely.
                    data = data[start : start + length]
                return data
            except urllib.error.HTTPError as exc:
                # If a cached signed CDN URL expired (401/403), re-resolve from origin once.
                if self.resolved_url is not None and exc.code in (401, 403, 404):
                    self.resolved_url = None
                    last_err = exc
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    last_err = exc
                    continue
                raise IOError(f"HTTP {exc.code} fetching {target} bytes={start}-{end}: {exc}") from exc
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise IOError(f"network error fetching {target} bytes={start}-{end}: {exc}") from exc
        raise IOError(f"failed to fetch {self.url} bytes={start}-{end}: {last_err}")

    def fetch_all_text(self) -> str:
        req = urllib.request.Request(
            self.url,
            headers=self._headers(self.url, None),
            method="GET",
        )
        with _HTTP_OPENER.open(req, timeout=self.timeout_s) as resp:
            raw = resp.read()
        self.http_requests += 1
        self.bytes_fetched += len(raw)
        return raw.decode("utf-8")


class _BufferedHTTPRangeStream:
    """Minimal seekable binary reader backed by `HTTPRangeClient` for header parsing."""

    def __init__(self, client: HTTPRangeClient, chunk_size: int = 256 * 1024):
        self._client = client
        self._chunk_size = chunk_size
        self._pos = 0
        self._buf_start = 0
        self._buf = b""

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        else:
            raise ValueError(f"unsupported seek whence={whence}")
        if self._pos < 0:
            raise ValueError("negative seek offset")
        return self._pos

    def read(self, n: int) -> bytes:
        if n <= 0:
            return b""
        end = self._pos + n
        if self._buf and self._pos >= self._buf_start and end <= self._buf_start + len(self._buf):
            rel = self._pos - self._buf_start
            self._pos = end
            return self._buf[rel : rel + n]
        fetch_len = max(n, self._chunk_size)
        if self._client.content_length is not None:
            rem = self._client.content_length - self._pos
            if rem <= 0:
                return b""
            fetch_len = min(fetch_len, rem)
        chunk = self._client.fetch_range(self._pos, fetch_len)
        self._buf_start = self._pos
        self._buf = chunk
        take = chunk[:n]
        self._pos += len(take)
        return take


def _parse_hf_uri(uri: str) -> tuple[str, str, str | None]:
    """Parse `hf://owner/repo[@rev][(/|:)filepath]` -> `(repo_id, revision, subpath)`."""
    body = uri[len("hf://") :].strip("/")
    if not body:
        raise ValueError(f"invalid Hugging Face URI: {uri!r}")

    subpath: str | None = None
    if ":" in body:
        head, subpath = body.split(":", 1)
        subpath = subpath.lstrip("/") or None
    else:
        parts = body.split("/")
        if len(parts) < 2:
            raise ValueError(
                f"invalid Hugging Face URI {uri!r}; expected hf://owner/repo or hf://owner/repo/file"
            )
        head = "/".join(parts[:2])
        if len(parts) > 2:
            subpath = "/".join(parts[2:])

    revision = "main"
    if "@" in head:
        head, revision = head.split("@", 1)
    parts = head.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"invalid Hugging Face repo id in {uri!r}")
    return f"{parts[0]}/{parts[1]}", revision, subpath


def _hf_resolve_url(repo_id: str, revision: str, filename: str) -> str:
    quoted = urllib.parse.quote(filename.lstrip("/"), safe="/")
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{quoted}"


def _hf_list_files(repo_id: str, revision: str, token: str | None) -> list[tuple[str, int]]:
    """Return `[(path, size_bytes), ...]` at top level of a Hugging Face model repo."""
    api_url = f"https://huggingface.co/api/models/{repo_id}/tree/{urllib.parse.quote(revision, safe='')}"
    client = HTTPRangeClient(api_url, token=token)
    entries = json.loads(client.fetch_all_text())
    files: list[tuple[str, int]] = []
    for item in entries:
        if item.get("type") == "file" and "path" in item:
            sz = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
            files.append((str(item["path"]), sz))
    return files


# ---------------------------------------------------------------------------
# TensorSpec and WeightStore (local + remote Range-streaming)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    path: Path | None
    offset: int
    nbytes: int
    remote_url: str | None = None


class WeightStore:
    """Unified random-access reader for local or remote GGUF & Safetensors checkpoints."""

    def __init__(
        self,
        format_name: str,
        specs: dict[str, TensorSpec],
        metadata: dict | None = None,
        *,
        is_remote: bool = False,
        remote_clients: dict[str, HTTPRangeClient] | None = None,
        lazy_safetensors_map: dict[str, str] | None = None,
        token: str | None = None,
        total_checkpoint_bytes: int | None = None,
    ):
        self.format_name = format_name
        self._specs = specs
        self.metadata = metadata or {}
        self.is_remote = is_remote
        self._remote_clients: dict[str, HTTPRangeClient] = remote_clients or {}
        self._lazy_safetensors_map: dict[str, str] = lazy_safetensors_map or {}
        self._parsed_remote_shards: set[str] = set()
        self._token = token
        self.total_checkpoint_bytes = total_checkpoint_bytes

    def tensor_names(self) -> list[str]:
        if not self._lazy_safetensors_map:
            return list(self._specs.keys())
        names = set(self._specs.keys()) | set(self._lazy_safetensors_map.keys())
        return sorted(names)

    def __contains__(self, name: str) -> bool:
        return name in self._specs or name in self._lazy_safetensors_map

    def _ensure_remote_shard_parsed(self, shard_url: str) -> None:
        if shard_url in self._parsed_remote_shards:
            return
        client = self._remote_clients.get(shard_url)
        if client is None:
            client = HTTPRangeClient(shard_url, token=self._token)
            self._remote_clients[shard_url] = client
        specs, meta = _parse_remote_safetensors_shard(shard_url, client)
        self._specs.update(specs)
        self.metadata.update(meta)
        self._parsed_remote_shards.add(shard_url)

    def get_spec(self, name: str) -> TensorSpec:
        if name not in self._specs and name in self._lazy_safetensors_map:
            self._ensure_remote_shard_parsed(self._lazy_safetensors_map[name])
        return self._specs[name]

    @property
    def bytes_fetched(self) -> int:
        return sum(c.bytes_fetched for c in self._remote_clients.values())

    @property
    def http_requests(self) -> int:
        return sum(c.http_requests for c in self._remote_clients.values())

    def transfer_stats(self) -> dict:
        known_total = self.total_checkpoint_bytes
        if known_total is None and self._remote_clients:
            lens = [c.content_length for c in self._remote_clients.values() if c.content_length]
            if lens and len(lens) == len(self._remote_clients):
                known_total = sum(lens)
        fetched = self.bytes_fetched
        frac = (fetched / known_total) if (known_total and known_total > 0) else None
        return {
            "is_remote": self.is_remote,
            "bytes_fetched": fetched,
            "http_requests": self.http_requests,
            "total_checkpoint_bytes": known_total,
            "fraction_fetched": frac,
        }

    def read_f32(self, name: str) -> np.ndarray:
        spec = self.get_spec(name)
        if spec.dtype not in SUPPORTED_DTYPES:
            raise NotImplementedError(
                f"tensor {name!r} has dtype {spec.dtype}; "
                f"supported dtypes are {', '.join(sorted(SUPPORTED_DTYPES))}"
            )
        if spec.remote_url is not None:
            client = self._remote_clients.get(spec.remote_url)
            if client is None:
                client = HTTPRangeClient(spec.remote_url, token=self._token)
                self._remote_clients[spec.remote_url] = client
            raw = client.fetch_range(spec.offset, spec.nbytes)
            if len(raw) != spec.nbytes:
                raise IOError(
                    f"{spec.remote_url}: truncated Range read for {name!r} ({len(raw)} < {spec.nbytes})"
                )
        else:
            assert spec.path is not None
            with spec.path.open("rb") as f:
                f.seek(spec.offset)
                raw = f.read(spec.nbytes)
            if len(raw) != spec.nbytes:
                raise IOError(
                    f"{spec.path}: truncated read for {name!r} ({len(raw)} < {spec.nbytes})"
                )

        return _dequantize_raw(spec.dtype, raw, spec.shape)


# ---------------------------------------------------------------------------
# GGUF & Safetensors header parsers (shared between local files & HTTP streams)
# ---------------------------------------------------------------------------


def _read_exact(f: BinaryIO | _BufferedHTTPRangeStream, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise IOError(f"unexpected EOF: wanted {n} bytes, got {len(data)}")
    return data


def _read_gguf_string(f: BinaryIO | _BufferedHTTPRangeStream) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, slen).decode("utf-8", errors="replace")


def _skip_gguf_value(f: BinaryIO | _BufferedHTTPRangeStream, vtype: int) -> None:
    if vtype in _GGUF_META_SCALAR_SIZES:
        f.seek(_GGUF_META_SCALAR_SIZES[vtype], 1)
        return
    if vtype == _GGUF_TYPE_STRING:
        (slen,) = struct.unpack("<Q", _read_exact(f, 8))
        f.seek(slen, 1)
        return
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _GGUF_META_SCALAR_SIZES:
            f.seek(_GGUF_META_SCALAR_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type)
        return
    raise ValueError(f"unknown GGUF metadata value type {vtype}")


def _read_gguf_scalar_or_skip(
    f: BinaryIO | _BufferedHTTPRangeStream,
    key: str,
    vtype: int,
    keep_keys: set[str],
):
    if key not in keep_keys:
        _skip_gguf_value(f, vtype)
        return None
    if vtype == 4:  # UINT32
        return struct.unpack("<I", _read_exact(f, 4))[0]
    if vtype == 5:  # INT32
        return struct.unpack("<i", _read_exact(f, 4))[0]
    if vtype == 10:  # UINT64
        return struct.unpack("<Q", _read_exact(f, 8))[0]
    if vtype == _GGUF_TYPE_STRING:
        return _read_gguf_string(f)
    _skip_gguf_value(f, vtype)
    return None


def _parse_gguf_stream(
    f: BinaryIO | _BufferedHTTPRangeStream,
    label: str,
    *,
    path: Path | None,
    remote_url: str | None,
) -> tuple[dict[str, TensorSpec], dict]:
    keep_keys = {
        "general.alignment",
        "general.architecture",
        "general.name",
    }
    meta: dict = {}
    magic = _read_exact(f, 4)
    if magic != GGUF_MAGIC:
        raise ValueError(f"{label}: bad GGUF magic {magic!r}")
    version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
    if version not in (2, 3):
        raise ValueError(f"{label}: unsupported GGUF version {version} (expected 2 or 3)")

    for _ in range(kv_count):
        key = _read_gguf_string(f)
        (vtype,) = struct.unpack("<I", _read_exact(f, 4))
        if key in keep_keys or key.endswith(".block_count") or key.endswith(".embedding_length"):
            val = _read_gguf_scalar_or_skip(f, key, vtype, keep_keys | {key})
            if val is not None:
                meta[key] = val
        else:
            _skip_gguf_value(f, vtype)

    raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(tensor_count):
        name = _read_gguf_string(f)
        (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
        dims_ggml = struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))
        ggml_type, rel_offset = struct.unpack("<IQ", _read_exact(f, 12))
        # GGML stores ne0 (contiguous/in_dim) first; reverse for NumPy row-major (out_dim, in_dim)
        shape = tuple(int(d) for d in reversed(dims_ggml))
        raw_tensors.append((name, shape, int(ggml_type), int(rel_offset)))

    alignment = int(meta.get("general.alignment", 32))
    pos = f.tell()
    data_offset = ((pos + alignment - 1) // alignment) * alignment

    specs: dict[str, TensorSpec] = {}
    for name, shape, ggml_type, rel_offset in raw_tensors:
        dtype = GGML_TYPE_NAMES.get(ggml_type, f"GGML_{ggml_type}")
        nbytes = _tensor_nbytes(dtype, shape) if dtype in SUPPORTED_DTYPES else 0
        specs[name] = TensorSpec(
            name=name,
            shape=shape,
            dtype=dtype,
            path=path,
            offset=data_offset + rel_offset,
            nbytes=nbytes,
            remote_url=remote_url,
        )
    return specs, meta


def _parse_gguf_shard(path: Path) -> tuple[dict[str, TensorSpec], dict]:
    with path.open("rb") as f:
        return _parse_gguf_stream(f, str(path), path=path, remote_url=None)


def _parse_remote_gguf_shard(url: str, client: HTTPRangeClient) -> tuple[dict[str, TensorSpec], dict]:
    stream = _BufferedHTTPRangeStream(client, chunk_size=256 * 1024)
    return _parse_gguf_stream(stream, url, path=None, remote_url=url)


def _parse_safetensors_header(
    header: dict,
    data_offset: int,
    *,
    path: Path | None,
    remote_url: str | None,
) -> tuple[dict[str, TensorSpec], dict]:
    meta = dict(header.get("__metadata__", {}))
    specs: dict[str, TensorSpec] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        specs[name] = TensorSpec(
            name=name,
            shape=tuple(int(d) for d in entry["shape"]),
            dtype=str(entry["dtype"]),
            path=path,
            offset=data_offset + int(start),
            nbytes=int(end) - int(start),
            remote_url=remote_url,
        )
    return specs, meta


def _parse_safetensors_shard(path: Path) -> tuple[dict[str, TensorSpec], dict]:
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", _read_exact(f, 8))
        header = json.loads(_read_exact(f, header_len).decode("utf-8"))
    return _parse_safetensors_header(header, 8 + header_len, path=path, remote_url=None)


def _parse_remote_safetensors_shard(
    url: str,
    client: HTTPRangeClient,
) -> tuple[dict[str, TensorSpec], dict]:
    # Fetch first 64 KiB; almost all Safetensors JSON headers fit in one Range request!
    initial = client.fetch_range(0, 65536)
    if len(initial) < 8:
        raise IOError(f"{url}: truncated safetensors header")
    (header_len,) = struct.unpack("<Q", initial[:8])
    needed = 8 + header_len
    if len(initial) >= needed:
        hdr_bytes = initial[8:needed]
    else:
        rest = client.fetch_range(len(initial), needed - len(initial))
        hdr_bytes = initial[8:] + rest
    header = json.loads(hdr_bytes.decode("utf-8"))
    return _parse_safetensors_header(header, needed, path=None, remote_url=url)


def _discover_shards(path: Path) -> tuple[str, list[Path]]:
    if path.is_dir():
        idx = path / "model.safetensors.index.json"
        if idx.exists():
            data = json.loads(idx.read_text(encoding="utf-8"))
            shard_names = sorted(set(data["weight_map"].values()))
            return "safetensors", [path / s for s in shard_names]
        st_files = sorted(path.glob("*.safetensors"))
        if st_files:
            return "safetensors", st_files
        gguf_files = sorted(path.glob("*.gguf"))
        if gguf_files:
            return "gguf", gguf_files
        raise ValueError(f"{path}: directory contains neither .gguf nor .safetensors files")

    if path.name.endswith(".index.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        shard_names = sorted(set(data["weight_map"].values()))
        return "safetensors", [path.parent / s for s in shard_names]

    m = _SHARD_RE.match(path.name)
    if m:
        prefix, _idx, total_str, ext = m.groups()
        total = int(total_str)
        shards = [
            path.parent / f"{prefix}-{i:05d}-of-{total:05d}.{ext}"
            for i in range(1, total + 1)
        ]
        existing = [p for p in shards if p.exists()]
        if len(existing) == total:
            return ext, existing

    if path.suffix == ".gguf":
        return "gguf", [path]
    if path.suffix == ".safetensors":
        return "safetensors", [path]
    raise ValueError(f"{path}: unsupported checkpoint path (expected .gguf, .safetensors, or dir)")


def _open_remote_url(url: str, token: str | None) -> WeightStore:
    parsed = urllib.parse.urlparse(url)
    base_name = Path(parsed.path).name
    lower_name = base_name.lower()

    if lower_name.endswith(".index.json"):
        idx_client = HTTPRangeClient(url, token=token)
        data = json.loads(idx_client.fetch_all_text())
        weight_map: dict[str, str] = data.get("weight_map", {})
        if not weight_map:
            raise ValueError(f"{url}: index.json has empty weight_map")
        parent_url = url.rsplit("/", 1)[0]
        lazy_map = {k: f"{parent_url}/{v}" for k, v in weight_map.items()}
        total_size = (data.get("metadata") or {}).get("total_size")
        return WeightStore(
            "safetensors",
            specs={},
            metadata=dict(data.get("metadata") or {}),
            is_remote=True,
            remote_clients={url: idx_client},
            lazy_safetensors_map=lazy_map,
            token=token,
            total_checkpoint_bytes=int(total_size) if total_size else None,
        )

    if lower_name.endswith(".safetensors"):
        client = HTTPRangeClient(url, token=token)
        specs, meta = _parse_remote_safetensors_shard(url, client)
        return WeightStore(
            "safetensors",
            specs=specs,
            metadata=meta,
            is_remote=True,
            remote_clients={url: client},
            token=token,
            total_checkpoint_bytes=client.content_length,
        )

    if lower_name.endswith(".gguf"):
        m = _SHARD_RE.match(base_name)
        urls = [url]
        if m:
            prefix, _idx, total_str, ext = m.groups()
            total = int(total_str)
            parent_url = url.rsplit("/", 1)[0]
            urls = [f"{parent_url}/{prefix}-{i:05d}-of-{total:05d}.{ext}" for i in range(1, total + 1)]
        all_specs: dict[str, TensorSpec] = {}
        all_meta: dict = {}
        clients: dict[str, HTTPRangeClient] = {}
        total_bytes = 0
        all_known = True
        for shard_url in urls:
            c = HTTPRangeClient(shard_url, token=token)
            specs, meta = _parse_remote_gguf_shard(shard_url, c)
            all_specs.update(specs)
            all_meta.update(meta)
            clients[shard_url] = c
            if c.content_length is not None:
                total_bytes += c.content_length
            else:
                all_known = False
        return WeightStore(
            "gguf",
            specs=all_specs,
            metadata=all_meta,
            is_remote=True,
            remote_clients=clients,
            token=token,
            total_checkpoint_bytes=total_bytes if all_known and total_bytes > 0 else None,
        )

    raise ValueError(
        f"{url}: unsupported remote checkpoint URL (expected .gguf, .safetensors, or .index.json)"
    )


def _open_hf_uri(uri: str, token: str | None) -> WeightStore:
    repo_id, revision, subpath = _parse_hf_uri(uri)
    if subpath is not None:
        return _open_remote_url(_hf_resolve_url(repo_id, revision, subpath), token=token)

    files = _hf_list_files(repo_id, revision, token=token)
    by_name = {name: sz for name, sz in files}

    if "model.safetensors.index.json" in by_name:
        store = _open_remote_url(
            _hf_resolve_url(repo_id, revision, "model.safetensors.index.json"), token=token
        )
        if store.total_checkpoint_bytes is None:
            st_total = sum(sz for name, sz in files if name.endswith(".safetensors"))
            if st_total > 0:
                store.total_checkpoint_bytes = st_total
        return store

    if "model.safetensors" in by_name:
        return _open_remote_url(_hf_resolve_url(repo_id, revision, "model.safetensors"), token=token)

    st_files = sorted(name for name, _ in files if name.endswith(".safetensors"))
    if len(st_files) == 1:
        return _open_remote_url(_hf_resolve_url(repo_id, revision, st_files[0]), token=token)

    gguf_files = sorted(name for name, _ in files if name.endswith(".gguf"))
    if len(gguf_files) == 1:
        return _open_remote_url(_hf_resolve_url(repo_id, revision, gguf_files[0]), token=token)
    if len(gguf_files) > 1:
        # Check if all GGUFs are shards of one model
        first_m = _SHARD_RE.match(Path(gguf_files[0]).name)
        if first_m:
            prefix = first_m.group(1)
            if all(Path(g).name.startswith(prefix + "-") for g in gguf_files):
                return _open_remote_url(_hf_resolve_url(repo_id, revision, gguf_files[0]), token=token)
        preview = ", ".join(gguf_files[:8])
        more = f" (+{len(gguf_files) - 8} more)" if len(gguf_files) > 8 else ""
        raise ValueError(
            f"{uri} contains multiple GGUF files ({preview}{more}); "
            f"specify one explicitly as hf://{repo_id}/{gguf_files[0]}"
        )

    raise ValueError(
        f"{uri}: no model.safetensors[.index.json] or .gguf file found at repo root"
    )


def open_weights(path: str | Path, token: str | None = None) -> WeightStore:
    """Open a local or remote (`hf://...` / `https://...`) GGUF or Safetensors checkpoint."""
    s = str(path)
    if _is_remote_source(s):
        eff_token = _get_hf_token(token)
        if s.startswith("hf://"):
            return _open_hf_uri(s, token=eff_token)
        return _open_remote_url(s, token=eff_token)

    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"checkpoint path not found: {root}")
    fmt, shards = _discover_shards(root)
    all_specs: dict[str, TensorSpec] = {}
    all_meta: dict = {}
    total_bytes = 0
    for shard in shards:
        total_bytes += shard.stat().st_size
        if fmt == "gguf":
            specs, meta = _parse_gguf_shard(shard)
        else:
            specs, meta = _parse_safetensors_shard(shard)
        all_specs.update(specs)
        all_meta.update(meta)
    return WeightStore(
        fmt,
        all_specs,
        all_meta,
        is_remote=False,
        total_checkpoint_bytes=total_bytes,
    )


# ---------------------------------------------------------------------------
# Minimal writers for offline unit tests and synthetic fixtures
# ---------------------------------------------------------------------------


def write_gguf_minimal(
    path: str | Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, int | str] | None = None,
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 file with F32/F16/BF16/Q8_0/Q4_K/Q6_K tensors (useful for tests)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})
    meta.setdefault("general.alignment", int(alignment))

    dtype_to_ggml = {
        "F32": GGML_TYPE_F32,
        "F16": GGML_TYPE_F16,
        "BF16": GGML_TYPE_BF16,
        "Q8_0": GGML_TYPE_Q8_0,
        "Q4_K": GGML_TYPE_Q4_K,
        "Q6_K": GGML_TYPE_Q6_K,
    }

    encoded_blobs: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for name, (arr, dtype) in tensors.items():
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == "F32":
            blob = arr_f32.astype("<f4").tobytes()
        elif dtype == "F16":
            blob = arr_f32.astype("<f2").tobytes()
        elif dtype == "BF16":
            blob = quantize_bf16(arr_f32)
        elif dtype == "Q8_0":
            blob = quantize_q8_0(arr_f32)
        elif dtype == "Q4_K":
            blob = quantize_q4_k(arr_f32)
        elif dtype == "Q6_K":
            blob = quantize_q6_k(arr_f32)
        else:
            raise ValueError(f"unsupported dtype {dtype!r}")
        encoded_blobs.append((name, arr_f32.shape, dtype_to_ggml[dtype], blob))

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", 3, len(encoded_blobs), len(meta))

    for k, v in meta.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, int):
            buf += struct.pack("<II", 4, int(v))  # UINT32
        elif isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<IQ", _GGUF_TYPE_STRING, len(vb)) + vb
        else:
            raise TypeError(f"unsupported metadata type for {k}: {type(v)}")

    rel_offset = 0
    offsets: list[int] = []
    for name, shape, ggml_type, blob in encoded_blobs:
        nb = name.encode("utf-8")
        dims_ggml = tuple(reversed(shape))
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims_ggml))
        for d in dims_ggml:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", ggml_type, rel_offset)
        offsets.append(rel_offset)
        rel_offset = ((rel_offset + len(blob) + alignment - 1) // alignment) * alignment

    pad = ((len(buf) + alignment - 1) // alignment) * alignment - len(buf)
    buf += b"\x00" * pad

    data_start = len(buf)
    for (_name, _shape, _ggml_type, blob), off in zip(encoded_blobs, offsets):
        cur = len(buf) - data_start
        if off > cur:
            buf += b"\x00" * (off - cur)
        buf += blob

    out_path.write_bytes(bytes(buf))
    return out_path


def write_safetensors_minimal(
    path: str | Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a valid `.safetensors` file with F32/F16/BF16 tensors (useful for tests/fixtures)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict = {}
    if metadata:
        header["__metadata__"] = dict(metadata)

    blobs: list[bytes] = []
    off = 0
    for name, (arr, dtype) in tensors.items():
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == "F32":
            blob = arr_f32.astype("<f4").tobytes()
        elif dtype == "F16":
            blob = arr_f32.astype("<f2").tobytes()
        elif dtype == "BF16":
            blob = quantize_bf16(arr_f32)
        else:
            raise ValueError(f"safetensors writer supports F32/F16/BF16, got {dtype!r}")
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in arr_f32.shape],
            "data_offsets": [off, off + len(blob)],
        }
        blobs.append(blob)
        off += len(blob)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)
    return out_path
