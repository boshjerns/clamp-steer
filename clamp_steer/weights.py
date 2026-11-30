"""Zero-dependency GGUF (v2/v3) and Safetensors multi-shard tensor reader.

Supports F32, F16, BF16, and GGUF Q8_0 tensors using only Python stdlib + NumPy.
All 2D weight matrices are returned in standard row-major `(out_dim, in_dim)`
float32 layout for both GGUF and Safetensors so residual-writing projections
always have shape `(d_model, d_in)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
from typing import BinaryIO

import numpy as np

GGUF_MAGIC = b"GGUF"

# GGML tensor types supported for weight-diff SVD
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
}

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


def dequantize_bf16(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def quantize_bf16(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> BF16 raw bytes."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    # IEEE round-to-nearest-even for BF16 truncation
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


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
    scales = np.ascontiguousarray(u8[:, :2]).view("<f2").astype(np.float32)  # (n_blocks, 1)
    qs = u8[:, 2:].view(np.int8).astype(np.float32)                          # (n_blocks, 32)
    return (qs * scales).reshape(shape)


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


def _tensor_nbytes(dtype: str, shape: tuple[int, ...]) -> int:
    n_elems = int(np.prod(shape))
    if dtype == "F32":
        return 4 * n_elems
    if dtype in ("F16", "BF16"):
        return 2 * n_elems
    if dtype == "Q8_0":
        if n_elems % 32 != 0:
            raise ValueError(f"Q8_0 shape {shape} not divisible by 32")
        return (n_elems // 32) * 34
    raise ValueError(f"unsupported dtype {dtype!r}")


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    path: Path
    offset: int
    nbytes: int


class WeightStore:
    """Unified random-access reader for GGUF and Safetensors checkpoints."""

    def __init__(self, format_name: str, specs: dict[str, TensorSpec], metadata: dict | None = None):
        self.format_name = format_name
        self._specs = specs
        self.metadata = metadata or {}

    def tensor_names(self) -> list[str]:
        return list(self._specs.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._specs

    def get_spec(self, name: str) -> TensorSpec:
        return self._specs[name]

    def read_f32(self, name: str) -> np.ndarray:
        spec = self._specs[name]
        if spec.dtype not in ("F32", "F16", "BF16", "Q8_0"):
            raise NotImplementedError(
                f"tensor {name!r} has dtype {spec.dtype}; supported dtypes are F32, F16, BF16, Q8_0"
            )
        with spec.path.open("rb") as f:
            f.seek(spec.offset)
            raw = f.read(spec.nbytes)
        if len(raw) != spec.nbytes:
            raise IOError(f"{spec.path}: truncated read for {name!r} ({len(raw)} < {spec.nbytes})")

        if spec.dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(spec.shape).copy()
        if spec.dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(spec.shape)
        if spec.dtype == "BF16":
            return dequantize_bf16(raw, spec.shape)
        if spec.dtype == "Q8_0":
            return dequantize_q8_0(raw, spec.shape)
        raise AssertionError("unreachable")


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise IOError(f"unexpected EOF: wanted {n} bytes, got {len(data)}")
    return data


def _read_gguf_string(f: BinaryIO) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, slen).decode("utf-8", errors="replace")


def _skip_gguf_value(f: BinaryIO, vtype: int) -> None:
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


def _read_gguf_scalar_or_skip(f: BinaryIO, key: str, vtype: int, keep_keys: set[str]):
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


def _parse_gguf_shard(path: Path) -> tuple[dict[str, TensorSpec], dict]:
    keep_keys = {
        "general.alignment",
        "general.architecture",
        "general.name",
    }
    meta: dict = {}
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: bad GGUF magic {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version} (expected 2 or 3)")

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
        nbytes = _tensor_nbytes(dtype, shape) if dtype in ("F32", "F16", "BF16", "Q8_0") else 0
        specs[name] = TensorSpec(
            name=name,
            shape=shape,
            dtype=dtype,
            path=path,
            offset=data_offset + rel_offset,
            nbytes=nbytes,
        )
    return specs, meta


def _parse_safetensors_shard(path: Path) -> tuple[dict[str, TensorSpec], dict]:
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", _read_exact(f, 8))
        header = json.loads(_read_exact(f, header_len).decode("utf-8"))
    data_offset = 8 + header_len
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
        )
    return specs, meta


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


def open_weights(path: str | Path) -> WeightStore:
    """Open a single-file or sharded GGUF or Safetensors checkpoint."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"checkpoint path not found: {root}")
    fmt, shards = _discover_shards(root)
    all_specs: dict[str, TensorSpec] = {}
    all_meta: dict = {}
    for shard in shards:
        if fmt == "gguf":
            specs, meta = _parse_gguf_shard(shard)
        else:
            specs, meta = _parse_safetensors_shard(shard)
        all_specs.update(specs)
        all_meta.update(meta)
    return WeightStore(fmt, all_specs, all_meta)


def write_gguf_minimal(
    path: str | Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, int | str] | None = None,
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 file with F32/F16/BF16/Q8_0 tensors (useful for tests/fixtures)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})
    meta.setdefault("general.alignment", int(alignment))

    dtype_to_ggml = {
        "F32": GGML_TYPE_F32,
        "F16": GGML_TYPE_F16,
        "BF16": GGML_TYPE_BF16,
        "Q8_0": GGML_TYPE_Q8_0,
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
