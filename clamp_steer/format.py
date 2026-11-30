"""Binary `.svec` v1 steering vector and `.sdump` v1 residual dump I/O.

Wire layout matches FORMAT.md (little-endian, natural 4-byte alignment):
  Header (32 B):
    magic[4]        = "SVEC"
    version         = uint32(1)
    n_layers        = uint32
    d_model         = uint32
    default_mode    = uint32 (0=clamp-sub, 1=clamp-add, 2=linear-sub, 3=linear-add)
    flags           = uint32 (0)
    reserved[8]     = 8 zero bytes
  Body:
    active[L]       = uint32 (0 or 1)
    tau[L]          = float32
    alpha[L]        = float32
    r_hat[L, D]     = float32 (unit L2 norm for every active layer)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Iterable, Sequence

import numpy as np

SVEC_MAGIC = b"SVEC"
SVEC_VERSION = 1
SVEC_HEADER_FMT = "<4sIIIII8s"
SVEC_HEADER_SIZE = struct.calcsize(SVEC_HEADER_FMT)
assert SVEC_HEADER_SIZE == 32

SDUMP_MAGIC = b"SDMP"
SDUMP_VERSION = 1
SDUMP_HEADER_FMT = "<4sIII"
SDUMP_HEADER_SIZE = struct.calcsize(SDUMP_HEADER_FMT)
assert SDUMP_HEADER_SIZE == 16

MODE_TO_ID: dict[str, int] = {
    "clamp-sub": 0,
    "clamp-add": 1,
    "linear-sub": 2,
    "linear-add": 3,
}
ID_TO_MODE: dict[int, str] = {v: k for k, v in MODE_TO_ID.items()}


@dataclass
class SteerVector:
    """In-memory representation of a `.svec` v1 steering sidecar."""

    n_layers: int
    d_model: int
    default_mode: str
    active: np.ndarray  # shape (L,), dtype bool
    tau: np.ndarray     # shape (L,), dtype float32
    alpha: np.ndarray   # shape (L,), dtype float32
    r_hat: np.ndarray   # shape (L, D), dtype float32
    flags: int = 0

    def __post_init__(self) -> None:
        if self.n_layers < 1 or self.d_model < 1:
            raise ValueError(
                f"n_layers ({self.n_layers}) and d_model ({self.d_model}) must be >= 1"
            )
        if self.default_mode not in MODE_TO_ID:
            raise ValueError(
                f"unknown default_mode {self.default_mode!r}; expected one of {sorted(MODE_TO_ID)}"
            )
        self.active = np.asarray(self.active, dtype=bool).reshape(self.n_layers)
        self.tau = np.asarray(self.tau, dtype=np.float32).reshape(self.n_layers)
        self.alpha = np.asarray(self.alpha, dtype=np.float32).reshape(self.n_layers)
        self.r_hat = np.asarray(self.r_hat, dtype=np.float32).reshape(
            self.n_layers, self.d_model
        )

    @property
    def active_indices(self) -> list[int]:
        return [int(i) for i in np.flatnonzero(self.active)]

    @property
    def n_active(self) -> int:
        return int(np.count_nonzero(self.active))

    def expected_byte_size(self) -> int:
        return SVEC_HEADER_SIZE + 12 * self.n_layers + 4 * self.n_layers * self.d_model

    def normalize(self, eps: float = 1e-12) -> "SteerVector":
        """Normalize active rows to unit L2 norm; zero inactive rows."""
        r = np.array(self.r_hat, dtype=np.float32, copy=True)
        act = np.array(self.active, dtype=bool, copy=True)
        for layer in range(self.n_layers):
            if not act[layer]:
                r[layer] = 0.0
                continue
            norm = float(np.linalg.norm(r[layer].astype(np.float64)))
            if not np.isfinite(norm) or norm < eps:
                raise ValueError(
                    f"active layer {layer} has invalid vector norm ({norm}); "
                    "deactivate the layer or provide a non-zero direction"
                )
            r[layer] = (r[layer].astype(np.float64) / norm).astype(np.float32)
        return SteerVector(
            n_layers=self.n_layers,
            d_model=self.d_model,
            default_mode=self.default_mode,
            active=act,
            tau=self.tau.copy(),
            alpha=self.alpha.copy(),
            r_hat=r,
            flags=self.flags,
        )

    def validate(self, norm_tol: float = 1e-4) -> None:
        """Validate shapes, finiteness, and unit-norm invariants."""
        if not np.all(np.isfinite(self.tau)):
            raise ValueError("tau contains non-finite values")
        if not np.all(np.isfinite(self.alpha)):
            raise ValueError("alpha contains non-finite values")
        if not np.all(np.isfinite(self.r_hat)):
            raise ValueError("r_hat contains non-finite values")
        for layer in self.active_indices:
            norm = float(np.linalg.norm(self.r_hat[layer].astype(np.float64)))
            if abs(norm - 1.0) > norm_tol:
                raise ValueError(
                    f"active layer {layer} is not unit-normalized (||r_hat||_2 = {norm:.6f})"
                )


def save_svec(path: str | Path, vec: SteerVector, auto_normalize: bool = True) -> Path:
    """Write a `.svec` v1 file to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    to_write = vec.normalize() if auto_normalize else vec
    to_write.validate()

    header = struct.pack(
        SVEC_HEADER_FMT,
        SVEC_MAGIC,
        SVEC_VERSION,
        to_write.n_layers,
        to_write.d_model,
        MODE_TO_ID[to_write.default_mode],
        int(to_write.flags),
        b"\x00" * 8,
    )
    active_u32 = to_write.active.astype("<u4")
    tau_f32 = to_write.tau.astype("<f4")
    alpha_f32 = to_write.alpha.astype("<f4")
    r_hat_f32 = np.ascontiguousarray(to_write.r_hat, dtype="<f4")

    with out_path.open("wb") as f:
        f.write(header)
        f.write(active_u32.tobytes())
        f.write(tau_f32.tobytes())
        f.write(alpha_f32.tobytes())
        f.write(r_hat_f32.tobytes())
    return out_path


def load_svec(path: str | Path, validate: bool = True) -> SteerVector:
    """Read a `.svec` v1 file from disk."""
    in_path = Path(path)
    raw = in_path.read_bytes()
    if len(raw) < SVEC_HEADER_SIZE:
        raise ValueError(f"{in_path}: file too small ({len(raw)} bytes < {SVEC_HEADER_SIZE})")

    magic, version, n_layers, d_model, mode_id, flags, _reserved = struct.unpack_from(
        SVEC_HEADER_FMT, raw, 0
    )
    if magic != SVEC_MAGIC:
        raise ValueError(f"{in_path}: bad magic {magic!r}, expected {SVEC_MAGIC!r}")
    if version != SVEC_VERSION:
        raise ValueError(f"{in_path}: unsupported version {version}, expected {SVEC_VERSION}")
    if mode_id not in ID_TO_MODE:
        raise ValueError(f"{in_path}: unknown mode id {mode_id}")
    if n_layers < 1 or d_model < 1:
        raise ValueError(f"{in_path}: invalid dimensions n_layers={n_layers}, d_model={d_model}")

    expected = SVEC_HEADER_SIZE + 12 * n_layers + 4 * n_layers * d_model
    if len(raw) != expected:
        raise ValueError(
            f"{in_path}: byte size mismatch (got {len(raw)}, expected {expected} "
            f"for L={n_layers}, D={d_model})"
        )

    off = SVEC_HEADER_SIZE
    active_u32 = np.frombuffer(raw, dtype="<u4", count=n_layers, offset=off).copy()
    off += 4 * n_layers
    tau = np.frombuffer(raw, dtype="<f4", count=n_layers, offset=off).copy()
    off += 4 * n_layers
    alpha = np.frombuffer(raw, dtype="<f4", count=n_layers, offset=off).copy()
    off += 4 * n_layers
    r_hat = (
        np.frombuffer(raw, dtype="<f4", count=n_layers * d_model, offset=off)
        .reshape(n_layers, d_model)
        .copy()
    )

    if np.any((active_u32 != 0) & (active_u32 != 1)):
        raise ValueError(f"{in_path}: active array must contain only 0 or 1")

    vec = SteerVector(
        n_layers=int(n_layers),
        d_model=int(d_model),
        default_mode=ID_TO_MODE[int(mode_id)],
        active=active_u32.astype(bool),
        tau=tau.astype(np.float32),
        alpha=alpha.astype(np.float32),
        r_hat=r_hat.astype(np.float32),
        flags=int(flags),
    )
    if validate:
        vec.validate()
    return vec


def inspect_svec(path: str | Path) -> dict:
    """Return structured diagnostics for a `.svec` file."""
    in_path = Path(path)
    vec = load_svec(in_path, validate=False)
    act_idx = vec.active_indices

    norms = np.linalg.norm(vec.r_hat.astype(np.float64), axis=1)
    active_norms = norms[vec.active] if act_idx else np.array([], dtype=np.float64)
    max_norm_err = float(np.max(np.abs(active_norms - 1.0))) if act_idx else 0.0

    adj_cos: list[float] = []
    for a, b in zip(act_idx, act_idx[1:]):
        if b == a + 1:
            denom = float(norms[a] * norms[b])
            if denom > 0.0:
                adj_cos.append(
                    float(np.dot(vec.r_hat[a].astype(np.float64), vec.r_hat[b].astype(np.float64)) / denom)
                )

    tau_act = vec.tau[vec.active] if act_idx else np.array([], dtype=np.float32)
    alpha_act = vec.alpha[vec.active] if act_idx else np.array([], dtype=np.float32)

    return {
        "path": str(in_path),
        "bytes": in_path.stat().st_size,
        "version": SVEC_VERSION,
        "n_layers": vec.n_layers,
        "d_model": vec.d_model,
        "default_mode": vec.default_mode,
        "flags": vec.flags,
        "n_active": len(act_idx),
        "active_layers": act_idx,
        "active_range": (act_idx[0], act_idx[-1]) if act_idx else None,
        "tau_min": float(np.min(tau_act)) if act_idx else None,
        "tau_median": float(np.median(tau_act)) if act_idx else None,
        "tau_max": float(np.max(tau_act)) if act_idx else None,
        "alpha_min": float(np.min(alpha_act)) if act_idx else None,
        "alpha_median": float(np.median(alpha_act)) if act_idx else None,
        "alpha_max": float(np.max(alpha_act)) if act_idx else None,
        "max_unit_norm_error": max_norm_err,
        "mean_adjacent_cosine": float(np.mean(adj_cos)) if adj_cos else None,
        "per_layer": [
            {
                "layer": i,
                "active": bool(vec.active[i]),
                "tau": float(vec.tau[i]),
                "alpha": float(vec.alpha[i]),
                "norm": float(norms[i]),
            }
            for i in range(vec.n_layers)
        ],
    }


def format_inspect_table(info: dict, show_layers: bool = False) -> str:
    """Format `inspect_svec` output for terminal display."""
    lines = [
        f"File:          {info['path']} ({info['bytes']:,} bytes, {info['bytes'] / 1024.0:.1f} KiB)",
        f"Format:        SVEC v{info['version']} (flags={info['flags']})",
        f"Shape:         n_layers={info['n_layers']}, d_model={info['d_model']}",
        f"Default mode:  {info['default_mode']}",
    ]
    if info["active_range"] is not None:
        lo, hi = info["active_range"]
        lines.append(
            f"Active layers: {info['n_active']}/{info['n_layers']} (span {lo}..{hi})"
        )
        lines.append(
            f"Tau (active):  min={info['tau_min']:.4f}, median={info['tau_median']:.4f}, max={info['tau_max']:.4f}"
        )
        lines.append(
            f"Alpha(active): min={info['alpha_min']:.4f}, median={info['alpha_median']:.4f}, max={info['alpha_max']:.4f}"
        )
        lines.append(f"Unit norm err: max |norm - 1| = {info['max_unit_norm_error']:.2e}")
        if info["mean_adjacent_cosine"] is not None:
            lines.append(f"Adj cosine:    mean = {info['mean_adjacent_cosine']:.4f}")
    else:
        lines.append(f"Active layers: 0/{info['n_layers']} (none)")

    if show_layers:
        lines.append("")
        lines.append(f"{'Layer':>5}  {'Act':>3}  {'Tau':>10}  {'Alpha':>8}  {'Norm':>10}")
        for row in info["per_layer"]:
            lines.append(
                f"{row['layer']:>5}  {int(row['active']):>3}  "
                f"{row['tau']:>10.4f}  {row['alpha']:>8.4f}  {row['norm']:>10.6f}"
            )
    return "\n".join(lines)


def merge_svec(
    vectors: Sequence[SteerVector | str | Path],
    weights: Sequence[float] | None = None,
    mode: str | None = None,
    active_policy: str = "union",
) -> SteerVector:
    """Merge multiple `.svec` vectors of identical `(n_layers, d_model)`.

    For each active layer, sums `w_i * r_hat_i` across contributing vectors and
    re-normalizes to unit norm. `tau` and `alpha` are averaged using `|w_i|`.
    """
    if len(vectors) < 1:
        raise ValueError("merge_svec requires at least one vector")
    loaded = [v if isinstance(v, SteerVector) else load_svec(v) for v in vectors]

    n_layers = loaded[0].n_layers
    d_model = loaded[0].d_model
    for idx, v in enumerate(loaded[1:], start=1):
        if v.n_layers != n_layers or v.d_model != d_model:
            raise ValueError(
                f"vector {idx} shape ({v.n_layers}, {v.d_model}) != ({n_layers}, {d_model})"
            )

    if weights is None:
        w = [1.0] * len(loaded)
    else:
        if len(weights) != len(loaded):
            raise ValueError(f"weights length ({len(weights)}) != vectors length ({len(loaded)})")
        w = [float(x) for x in weights]

    if active_policy not in ("union", "intersection"):
        raise ValueError(f"active_policy must be 'union' or 'intersection', got {active_policy!r}")

    out_active = np.zeros(n_layers, dtype=bool)
    out_tau = np.zeros(n_layers, dtype=np.float32)
    out_alpha = np.ones(n_layers, dtype=np.float32)
    out_r = np.zeros((n_layers, d_model), dtype=np.float32)

    for layer in range(n_layers):
        contributors = [
            (v, wi) for v, wi in zip(loaded, w) if bool(v.active[layer]) and wi != 0.0
        ]
        if active_policy == "intersection" and len(contributors) != len(loaded):
            continue
        if not contributors:
            continue

        acc = np.zeros(d_model, dtype=np.float64)
        tau_num = 0.0
        alpha_num = 0.0
        w_abs_sum = 0.0
        for v, wi in contributors:
            acc += wi * v.r_hat[layer].astype(np.float64)
            aw = abs(wi)
            tau_num += aw * float(v.tau[layer])
            alpha_num += aw * float(v.alpha[layer])
            w_abs_sum += aw

        norm = float(np.linalg.norm(acc))
        if norm < 1e-12:
            # Opposite vectors cancelled out; deactivate cleanly.
            continue
        out_active[layer] = True
        out_r[layer] = (acc / norm).astype(np.float32)
        out_tau[layer] = np.float32(tau_num / w_abs_sum)
        out_alpha[layer] = np.float32(alpha_num / w_abs_sum)

    return SteerVector(
        n_layers=n_layers,
        d_model=d_model,
        default_mode=mode if mode is not None else loaded[0].default_mode,
        active=out_active,
        tau=out_tau,
        alpha=out_alpha,
        r_hat=out_r,
    )


def save_sdump(path: str | Path, activations: np.ndarray, append: bool = False) -> Path:
    """Write `(L, D)` or `(N, L, D)` FP32 residual activations in `.sdump` v1 format."""
    arr = np.asarray(activations, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"activations must have shape (L, D) or (N, L, D), got {arr.shape}")

    n_rec, n_layers, d_model = arr.shape
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(SDUMP_HEADER_FMT, SDUMP_MAGIC, SDUMP_VERSION, n_layers, d_model)
    mode = "ab" if append else "wb"
    with out_path.open(mode) as f:
        for i in range(n_rec):
            f.write(header)
            f.write(np.ascontiguousarray(arr[i], dtype="<f4").tobytes())
    return out_path


def load_sdump(path: str | Path) -> np.ndarray:
    """Load residual activations from a `.sdump` file, directory of `.sdump` files, or `.npy`.

    Returns float32 array of shape `(N, n_layers, d_model)`.
    """
    in_path = Path(path)
    if in_path.is_dir():
        files = sorted(in_path.glob("*.sdump"))
        if not files:
            files = sorted(in_path.glob("*.npy"))
        if not files:
            raise ValueError(f"{in_path}: directory contains no .sdump or .npy files")
        chunks = [load_sdump(p) for p in files]
        return np.concatenate(chunks, axis=0)

    if in_path.suffix == ".npy":
        arr = np.load(in_path).astype(np.float32, copy=False)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3:
            raise ValueError(f"{in_path}: expected 2D or 3D .npy array, got shape {arr.shape}")
        return arr

    raw = in_path.read_bytes()
    if len(raw) < SDUMP_HEADER_SIZE:
        raise ValueError(f"{in_path}: file too small ({len(raw)} bytes)")

    records: list[np.ndarray] = []
    off = 0
    ref_shape: tuple[int, int] | None = None
    while off < len(raw):
        if len(raw) - off < SDUMP_HEADER_SIZE:
            raise ValueError(f"{in_path}: truncated record header at offset {off}")
        magic, version, n_layers, d_model = struct.unpack_from(SDUMP_HEADER_FMT, raw, off)
        off += SDUMP_HEADER_SIZE
        if magic != SDUMP_MAGIC:
            raise ValueError(f"{in_path}: bad record magic {magic!r} at offset {off - SDUMP_HEADER_SIZE}")
        if version != SDUMP_VERSION:
            raise ValueError(f"{in_path}: unsupported sdump version {version}")
        if ref_shape is None:
            ref_shape = (int(n_layers), int(d_model))
        elif (int(n_layers), int(d_model)) != ref_shape:
            raise ValueError(
                f"{in_path}: inconsistent record shape {(n_layers, d_model)} != {ref_shape}"
            )
        payload_bytes = 4 * n_layers * d_model
        if len(raw) - off < payload_bytes:
            raise ValueError(f"{in_path}: truncated record payload at offset {off}")
        rec = (
            np.frombuffer(raw, dtype="<f4", count=n_layers * d_model, offset=off)
            .reshape(n_layers, d_model)
            .copy()
        )
        off += payload_bytes
        records.append(rec)

    if not records:
        raise ValueError(f"{in_path}: no records found")
    return np.stack(records, axis=0).astype(np.float32, copy=False)


def apply_steer_numpy(
    h: np.ndarray,
    vec: SteerVector,
    layer: int,
    mode: str | None = None,
    global_alpha: float = 1.0,
) -> np.ndarray:
    """Reference NumPy implementation of the on-device predicate math in FORMAT.md.

    Guarantees bit-exact preservation of `h` (zero writes) whenever the layer is
    inactive, effective alpha is 0, or `s <= tau` in clamp modes.
    """
    out = np.array(h, copy=True)
    if not bool(vec.active[layer]):
        return out

    eff_mode = vec.default_mode if mode is None else mode
    if eff_mode not in MODE_TO_ID:
        raise ValueError(f"unknown mode {eff_mode!r}")

    eff_alpha = float(global_alpha) * float(vec.alpha[layer])
    if eff_alpha == 0.0:
        return out

    r = vec.r_hat[layer].astype(np.float32, copy=False)
    tau = float(vec.tau[layer])

    squeeze = out.ndim == 1
    rows = out[None, :] if squeeze else out.reshape(-1, out.shape[-1])
    if rows.shape[-1] != vec.d_model:
        raise ValueError(f"hidden dim {rows.shape[-1]} != vec.d_model {vec.d_model}")

    for i in range(rows.shape[0]):
        row_f32 = rows[i].astype(np.float32, copy=False)
        s = float(np.dot(row_f32, r))
        scale = 0.0
        if eff_mode == "clamp-sub":
            if s > tau:
                scale = -eff_alpha * (s - tau)
        elif eff_mode == "clamp-add":
            if s > tau:
                scale = eff_alpha * (s - tau)
        elif eff_mode == "linear-sub":
            scale = -eff_alpha * s
        elif eff_mode == "linear-add":
            scale = eff_alpha

        if scale != 0.0:
            rows[i] = (row_f32 + np.float32(scale) * r).astype(rows.dtype)

    return rows[0] if squeeze else rows.reshape(out.shape)
