"""Steering vector extraction from prompt activations or weight diffs.

Two extraction paths:
  1. Prompt contrast (`extract_from_prompts`): collects post-layer residual
     activations via `llama-cli --clamp-steer-dump` (or reads pre-dumped
     `.sdump`/`.npy` arrays) and computes per-layer difference-of-means unit
     directions.
  2. Weight-diff SVD (`extract_from_diff`): zero-inference, matrix-free rank-1
     SVD of `DeltaW = W_base - W_mod` across GGUF or Safetensors checkpoints
     (F32/F16/BF16/Q8_0) without ever materializing a `[d_model, d_model]`
     Gram matrix.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Iterable, Sequence

import numpy as np

from .format import SteerVector, load_sdump, save_sdump, save_svec
from .weights import WeightStore, open_weights

# Default residual-writing projection patterns (GGUF + HF Safetensors)
DEFAULT_RESIDUAL_WRITE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # GGUF naming
    re.compile(
        r"^blk\.(?P<layer>\d+)\."
        r"(?:attn_output|ssm_out|ffn_down|ffn_down_shexp)\.weight$"
    ),
    # HuggingFace Safetensors naming (dense, GQA, hybrid SSM/DeltaNet, MoE shared expert)
    re.compile(
        r"^(?:model\.)?layers\.(?P<layer>\d+)\."
        r"(?:self_attn\.o_proj|linear_attn\.out_proj|ssm\.out_proj|"
        r"mlp\.down_proj|mlp\.shared_expert\.down_proj|mlp\.shared_experts\.down_proj)\.weight$"
    ),
)


def load_prompts(path: str | Path) -> list[str]:
    """Load prompts from a `.txt` (one per line, `#` comments ignored) or `.jsonl` file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"prompt file not found: {p}")
    lines = p.read_text(encoding="utf-8").splitlines()
    prompts: list[str] = []
    if p.suffix == ".jsonl":
        for line in lines:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            text = obj.get("prompt") or obj.get("text") or obj.get("content")
            if text is None:
                raise ValueError(f"{p}: JSONL entry missing 'prompt'/'text'/'content' key")
            prompts.append(str(text))
    else:
        for line in lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            prompts.append(s)
    if not prompts:
        raise ValueError(f"{p}: contains no prompts")
    return prompts


def parse_layer_range(spec: str | None, n_layers: int) -> set[int]:
    """Parse layer selection like `'10:42'`, `'5,10,15'`, `'all'`, or `None`."""
    if spec is None or spec.strip().lower() == "all":
        return set(range(n_layers))
    selected: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            lo_s, hi_s = part.split(":", 1)
            lo = int(lo_s) if lo_s.strip() else 0
            hi = int(hi_s) if hi_s.strip() else n_layers
            for idx in range(max(0, lo), min(n_layers, hi)):
                selected.add(idx)
        elif "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo = int(lo_s)
            hi = int(hi_s)
            for idx in range(max(0, lo), min(n_layers, hi + 1)):
                selected.add(idx)
        else:
            idx = int(part)
            if 0 <= idx < n_layers:
                selected.add(idx)
    return selected


def compute_cohen_d(pos: np.ndarray, neg: np.ndarray) -> float:
    """Compute pooled-standard-deviation Cohen's d between positive and negative projections."""
    p = np.asarray(pos, dtype=np.float64)
    n = np.asarray(neg, dtype=np.float64)
    var_p = float(np.var(p, ddof=1)) if p.size > 1 else 0.0
    var_n = float(np.var(n, ddof=1)) if n.size > 1 else 0.0
    pooled = np.sqrt(0.5 * (var_p + var_n))
    if pooled < 1e-12:
        diff = float(np.mean(p) - np.mean(n))
        if abs(diff) < 1e-12:
            return 0.0
        return float(np.sign(diff) * 1e6)
    return float((np.mean(p) - np.mean(n)) / pooled)


def compute_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC (pure NumPy)."""
    p = np.asarray(pos, dtype=np.float64).reshape(-1)
    n = np.asarray(neg, dtype=np.float64).reshape(-1)
    if p.size == 0 or n.size == 0:
        return 0.5
    # Broadcast comparison for small/medium calibration sets; rank-based for large sets.
    if p.size * n.size <= 250_000:
        diff = p[:, None] - n[None, :]
        wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
        return float(wins / (p.size * n.size))

    combined = np.concatenate([p, n])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(combined.size, dtype=np.float64)
    sorted_vals = combined[order]
    i = 0
    while i < sorted_vals.size:
        j = i + 1
        while j < sorted_vals.size and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    r_pos = float(np.sum(ranks[: p.size]))
    u = r_pos - p.size * (p.size + 1) / 2.0
    return float(u / (p.size * n.size))


def collect_residual_dumps(
    prompts: Sequence[str],
    model_path: str | Path,
    llama_cli: str | Path = "llama-cli",
    out_sdump: str | Path | None = None,
    n_predict: int = 1,
    extra_args: Sequence[str] | None = None,
    timeout_s: int = 300,
) -> np.ndarray:
    """Run patched `llama-cli --clamp-steer-dump` over prompts and return `(N, L, D)` FP32."""
    records: list[np.ndarray] = []
    extra = list(extra_args or [])
    with tempfile.TemporaryDirectory(prefix="clamp_steer_dump_") as tmp:
        tmp_dir = Path(tmp)
        for idx, prompt in enumerate(prompts):
            rec_path = tmp_dir / f"prompt_{idx:05d}.sdump"
            cmd = [
                str(llama_cli),
                "-m",
                str(model_path),
                "--clamp-steer-dump",
                str(rec_path),
                "-n",
                str(n_predict),
                "--temp",
                "0",
                "--no-display-prompt",
                "-p",
                prompt,
                *extra,
            ]
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"llama-cli failed on prompt {idx} (rc={proc.returncode}):\n"
                    f"cmd: {' '.join(cmd)}\nstderr:\n{proc.stderr[-1000:]}"
                )
            if not rec_path.exists():
                raise RuntimeError(
                    f"llama-cli succeeded on prompt {idx} but did not write {rec_path}; "
                    "verify that llama-cli includes the --clamp-steer-dump patch"
                )
            arr = load_sdump(rec_path)
            records.append(arr[-1])

    stacked = np.stack(records, axis=0).astype(np.float32)
    if out_sdump is not None:
        save_sdump(out_sdump, stacked, append=False)
    return stacked


def extract_from_activations(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    mode: str = "clamp-add",
    layer_range: str | None = None,
    min_cohen_d: float = 0.0,
    min_auroc: float = 0.0,
    alpha: float = 1.0,
) -> tuple[SteerVector, dict]:
    """Compute per-layer difference-of-means unit directions from `(N, L, D)` activation arrays."""
    pos = np.asarray(pos_acts, dtype=np.float32)
    neg = np.asarray(neg_acts, dtype=np.float32)
    if pos.ndim != 3 or neg.ndim != 3:
        raise ValueError(f"activations must be 3D (N, L, D); got pos={pos.shape}, neg={neg.shape}")
    if pos.shape[1:] != neg.shape[1:]:
        raise ValueError(f"shape mismatch: pos={pos.shape[1:]} vs neg={neg.shape[1:]}")

    n_layers, d_model = int(pos.shape[1]), int(pos.shape[2])
    allowed = parse_layer_range(layer_range, n_layers)

    active = np.zeros(n_layers, dtype=bool)
    tau = np.zeros(n_layers, dtype=np.float32)
    alpha_arr = np.full(n_layers, float(alpha), dtype=np.float32)
    r_hat = np.zeros((n_layers, d_model), dtype=np.float32)
    layer_stats: list[dict] = []

    for layer in range(n_layers):
        mu_pos = np.mean(pos[:, layer, :].astype(np.float64), axis=0)
        mu_neg = np.mean(neg[:, layer, :].astype(np.float64), axis=0)
        diff = mu_pos - mu_neg
        norm = float(np.linalg.norm(diff))
        if norm < 1e-12:
            layer_stats.append(
                {
                    "layer": layer,
                    "active": False,
                    "diff_norm": norm,
                    "auroc": 0.5,
                    "cohen_d": 0.0,
                    "mean_pos": 0.0,
                    "mean_neg": 0.0,
                }
            )
            continue

        unit = (diff / norm).astype(np.float32)
        s_pos = pos[:, layer, :] @ unit
        s_neg = neg[:, layer, :] @ unit
        auroc = compute_auroc(s_pos, s_neg)
        cohen_d = compute_cohen_d(s_pos, s_neg)

        is_act = (layer in allowed) and (auroc >= min_auroc) and (cohen_d >= min_cohen_d)
        if is_act:
            active[layer] = True
            r_hat[layer] = unit

        layer_stats.append(
            {
                "layer": layer,
                "active": bool(is_act),
                "diff_norm": norm,
                "auroc": auroc,
                "cohen_d": cohen_d,
                "mean_pos": float(np.mean(s_pos)),
                "mean_neg": float(np.mean(s_neg)),
            }
        )

    vec = SteerVector(
        n_layers=n_layers,
        d_model=d_model,
        default_mode=mode,
        active=active,
        tau=tau,
        alpha=alpha_arr,
        r_hat=r_hat,
    )
    report = {
        "method": "from-prompts",
        "n_pos": int(pos.shape[0]),
        "n_neg": int(neg.shape[0]),
        "n_layers": n_layers,
        "d_model": d_model,
        "n_active": vec.n_active,
        "default_mode": mode,
        "layers": layer_stats,
    }
    return vec, report


def extract_from_prompts(
    positive_path: str | Path,
    negative_path: str | Path,
    out_path: str | Path | None = None,
    model_path: str | Path | None = None,
    llama_cli: str | Path = "llama-cli",
    mode: str = "clamp-add",
    layer_range: str | None = None,
    min_cohen_d: float = 0.0,
    min_auroc: float = 0.0,
    alpha: float = 1.0,
    save_dumps_dir: str | Path | None = None,
    extra_args: Sequence[str] | None = None,
) -> tuple[SteerVector, dict]:
    """Extract `.svec` from positive/negative prompt files or pre-dumped `.sdump`/`.npy` files."""
    pos_p = Path(positive_path)
    neg_p = Path(negative_path)

    def _load_or_dump(p: Path, label: str) -> np.ndarray:
        if p.is_dir() or p.suffix in (".sdump", ".npy"):
            return load_sdump(p)
        if model_path is None:
            raise ValueError(
                f"model_path (-m) is required when extracting from prompt text file {p}"
            )
        prompts = load_prompts(p)
        dump_out = Path(save_dumps_dir) / f"{label}.sdump" if save_dumps_dir else None
        return collect_residual_dumps(
            prompts=prompts,
            model_path=model_path,
            llama_cli=llama_cli,
            out_sdump=dump_out,
            extra_args=extra_args,
        )

    pos_acts = _load_or_dump(pos_p, "positive")
    neg_acts = _load_or_dump(neg_p, "negative")
    vec, report = extract_from_activations(
        pos_acts=pos_acts,
        neg_acts=neg_acts,
        mode=mode,
        layer_range=layer_range,
        min_cohen_d=min_cohen_d,
        min_auroc=min_auroc,
        alpha=alpha,
    )
    if out_path is not None:
        save_svec(out_path, vec)
    return vec, report


def matrix_free_rank1_svd(
    deltas: Sequence[np.ndarray],
    n_iters: int = 24,
    tol: float = 1e-12,
    col_chunk: int = 8192,
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Compute top left singular vector of horizontal concat `[DeltaW_1, ..., DeltaW_M]`.

    Never materializes the `[d_model, d_model]` Gram matrix `DeltaW @ DeltaW.T`.
    Uses streaming column chunks and FP64 power iteration.

    Returns:
        `(u_1, sigma_1, rank1_energy)` where `u_1` has shape `(d_model,)` float32,
        `sigma_1` is the top singular value, and `rank1_energy = sigma_1^2 / ||DeltaW||_F^2`.
    """
    if not deltas:
        raise ValueError("deltas must be non-empty")
    d_model = int(deltas[0].shape[0])
    for m in deltas:
        if m.ndim != 2 or m.shape[0] != d_model:
            raise ValueError(f"all delta matrices must be 2D with {d_model} rows, got {m.shape}")

    frob_sq = 0.0
    rng = np.random.default_rng(seed)
    u = np.zeros(d_model, dtype=np.float64)

    # Pass 1: exact Frobenius norm squared + random-sketch initialization `DeltaW @ g`
    for m in deltas:
        cols = m.shape[1]
        for c0 in range(0, cols, col_chunk):
            block = m[:, c0 : c0 + col_chunk].astype(np.float64, copy=False)
            frob_sq += float(np.sum(block * block))
            g = rng.standard_normal(block.shape[1])
            u += block @ g

    if frob_sq <= 0.0:
        return np.zeros(d_model, dtype=np.float32), 0.0, 0.0

    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-15:
        u = rng.standard_normal(d_model)
        u_norm = float(np.linalg.norm(u))
    u /= u_norm

    sigma_sq = 0.0
    for _ in range(n_iters):
        u_next = np.zeros(d_model, dtype=np.float64)
        for m in deltas:
            cols = m.shape[1]
            for c0 in range(0, cols, col_chunk):
                block = m[:, c0 : c0 + col_chunk].astype(np.float64, copy=False)
                v = block.T @ u
                u_next += block @ v
        sigma_sq = float(np.linalg.norm(u_next))
        if sigma_sq <= 0.0:
            return np.zeros(d_model, dtype=np.float32), 0.0, 0.0
        u_new = u_next / sigma_sq
        align = abs(float(np.dot(u_new, u)))
        u = u_new
        if 1.0 - align < tol:
            break

    sigma_1 = float(np.sqrt(sigma_sq))
    rank1_energy = min(1.0, float(sigma_sq / frob_sq))
    return u.astype(np.float32), sigma_1, rank1_energy


def _match_residual_tensors(
    store: WeightStore,
    custom_pattern: str | None = None,
) -> dict[int, list[str]]:
    patterns = (
        (re.compile(custom_pattern),)
        if custom_pattern is not None
        else DEFAULT_RESIDUAL_WRITE_PATTERNS
    )
    by_layer: dict[int, list[str]] = {}
    for name in store.tensor_names():
        for pat in patterns:
            m = pat.match(name)
            if m:
                layer = int(m.group("layer"))
                by_layer.setdefault(layer, []).append(name)
                break
    for layer in by_layer:
        by_layer[layer].sort()
    return by_layer


def extract_from_diff(
    base_path: str | Path,
    modified_path: str | Path,
    out_path: str | Path | None = None,
    mode: str = "clamp-sub",
    tensor_pattern: str | None = None,
    min_diff_norm: float = 1e-5,
    min_rank1_energy: float = 0.0,
    layer_range: str | None = None,
    alpha: float = 1.0,
    n_iters: int = 24,
    align_adjacent_signs: bool = True,
) -> tuple[SteerVector, dict]:
    """Zero-inference matrix-free rank-1 SVD of `DeltaW = W_base - W_mod` per layer."""
    base_store = open_weights(base_path)
    mod_store = open_weights(modified_path)

    base_layers = _match_residual_tensors(base_store, custom_pattern=tensor_pattern)
    if not base_layers:
        raise ValueError(
            "no residual-writing projection tensors matched in base checkpoint; "
            "pass --tensor-pattern with a named (?P<layer>\\d+) group"
        )

    n_layers = max(base_layers.keys()) + 1
    # Infer d_model from first matched 2D tensor's out_dim (shape[0])
    sample_name = base_layers[min(base_layers.keys())][0]
    sample_spec = base_store.get_spec(sample_name)
    if len(sample_spec.shape) != 2:
        raise ValueError(f"expected 2D projection tensor for {sample_name}, got {sample_spec.shape}")
    d_model = int(sample_spec.shape[0])
    allowed = parse_layer_range(layer_range, n_layers)

    active = np.zeros(n_layers, dtype=bool)
    tau = np.zeros(n_layers, dtype=np.float32)
    alpha_arr = np.full(n_layers, float(alpha), dtype=np.float32)
    r_hat = np.zeros((n_layers, d_model), dtype=np.float32)
    layer_stats: list[dict] = []
    prev_u: np.ndarray | None = None

    for layer in range(n_layers):
        names = [n for n in base_layers.get(layer, []) if n in mod_store]
        if not names or layer not in allowed:
            layer_stats.append(
                {
                    "layer": layer,
                    "active": False,
                    "tensors": names,
                    "sigma_1": 0.0,
                    "rank1_energy": 0.0,
                }
            )
            continue

        deltas: list[np.ndarray] = []
        for name in names:
            w_base = base_store.read_f32(name)
            w_mod = mod_store.read_f32(name)
            if w_base.shape != w_mod.shape:
                raise ValueError(
                    f"shape mismatch for {name}: base={w_base.shape} vs mod={w_mod.shape}"
                )
            if w_base.ndim != 2 or w_base.shape[0] != d_model:
                continue
            delta = w_base - w_mod
            deltas.append(delta)

        if not deltas:
            layer_stats.append(
                {
                    "layer": layer,
                    "active": False,
                    "tensors": names,
                    "sigma_1": 0.0,
                    "rank1_energy": 0.0,
                }
            )
            continue

        u, sigma_1, rank1_energy = matrix_free_rank1_svd(deltas, n_iters=n_iters, seed=layer)
        # Release layer deltas immediately before moving to the next layer.
        deltas.clear()

        is_act = (sigma_1 >= min_diff_norm) and (rank1_energy >= min_rank1_energy)
        if is_act:
            if align_adjacent_signs and prev_u is not None:
                if float(np.dot(u.astype(np.float64), prev_u.astype(np.float64))) < 0.0:
                    u = -u
            prev_u = u
            active[layer] = True
            r_hat[layer] = u

        layer_stats.append(
            {
                "layer": layer,
                "active": bool(is_act),
                "tensors": names,
                "sigma_1": sigma_1,
                "rank1_energy": rank1_energy,
            }
        )

    vec = SteerVector(
        n_layers=n_layers,
        d_model=d_model,
        default_mode=mode,
        active=active,
        tau=tau,
        alpha=alpha_arr,
        r_hat=r_hat,
    )
    if out_path is not None:
        save_svec(out_path, vec)

    report = {
        "method": "from-diff",
        "base_format": base_store.format_name,
        "modified_format": mod_store.format_name,
        "n_layers": n_layers,
        "d_model": d_model,
        "n_active": vec.n_active,
        "default_mode": mode,
        "sign_note": (
            "SVD recovers directions up to +-1 sign per layer. "
            "Run `clamp-steer calibrate` with normal/trigger prompts to orient signs and fit tau_l."
        ),
        "layers": layer_stats,
    }
    return vec, report
