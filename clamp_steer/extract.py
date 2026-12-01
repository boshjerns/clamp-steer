"""Steering vector extraction from prompt activations or weight diffs.

Two extraction paths:
  1. Prompt contrast (`extract_from_prompts`): collects post-layer residual
     activations via `llama-cli --clamp-steer-dump` (and optionally position-0
     BOS via `--clamp-steer-dump-bos`, or reads pre-dumped `.sdump`/`.npy`)
     and computes per-layer difference-of-means unit directions. For `rank=2`,
     uses live iterative residual extraction (clamping `u1` on Pass 2 to expose
     backup/secondary circuits) when `llama-cli` is available, or contrastive
     residual covariance on static dumps.
  2. Weight-diff SVD (`extract_from_diff`): zero-inference, matrix-free rank-1
     or rank-2 SVD of `DeltaW = W_base - W_mod` across local or remote
     (`hf://...` / `https://...` HTTP Range-streamed) GGUF or Safetensors
     checkpoints (F32/F16/BF16/Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K) without ever
     materializing a `[d_model, d_model]` Gram matrix or saving full remote
     checkpoints to disk.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Sequence

import numpy as np

from .format import (
    SVEC_VERSION_V2,
    SteerVector,
    gram_schmidt_r2_fp64,
    load_sdump,
    save_sdump,
    save_svec,
)
from .weights import WeightStore, open_weights

# Default residual-writing projection patterns (GGUF + HF Safetensors)
DEFAULT_RESIDUAL_WRITE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # GGUF naming
    re.compile(
        r"^blk\.(?P<layer>\d+)\."
        r"(?P<proj>attn_output|attn_output_b|ssm_out|ffn_down|ffn_down_shexp)\.weight$"
    ),
    # HuggingFace Safetensors naming (dense, GQA, hybrid SSM/DeltaNet/GDN, VL language_model, MoE shared expert)
    re.compile(
        r"^(?:(?:model\.)?(?:language_model\.)?)?layers\.(?P<layer>\d+)\."
        r"(?P<proj>self_attn\.o_proj|linear_attn\.out_proj|ssm\.out_proj|"
        r"mlp\.down_proj|mlp\.shared_expert\.down_proj|mlp\.shared_experts\.down_proj)\.weight$"
    ),
)

_PROJ_SITE_MAP: dict[str, tuple[str, str]] = {
    "attn_output": ("attn", "attn_out"),
    "self_attn.o_proj": ("attn", "attn_out"),
    "attn_output_b": ("attn", "attn_out_b"),
    "ssm_out": ("attn", "ssm_out"),
    "linear_attn.out_proj": ("attn", "ssm_out"),
    "ssm.out_proj": ("attn", "ssm_out"),
    "ffn_down": ("ffn", "ffn_down"),
    "mlp.down_proj": ("ffn", "ffn_down"),
    "ffn_down_shexp": ("ffn", "ffn_down_shexp"),
    "mlp.shared_expert.down_proj": ("ffn", "ffn_down_shexp"),
    "mlp.shared_experts.down_proj": ("ffn", "ffn_down_shexp"),
}

_CLI_CAPS_CACHE: dict[str, dict[str, bool]] = {}


def probe_llama_cli_caps(llama_cli: str | Path) -> dict[str, bool]:
    """Probe (and cache) optional flags supported by `llama-cli` via `--help`."""
    key = str(llama_cli)
    if key in _CLI_CAPS_CACHE:
        return _CLI_CAPS_CACHE[key]
    caps = {
        "bos_dump": False,
        "no_warmup": False,
        "simple_io": False,
        "single_turn": False,
        "no_cnv": False,
    }
    try:
        proc = subprocess.run(
            [key, "--help"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
        help_txt = proc.stdout + "\n" + proc.stderr
        caps["bos_dump"] = "--clamp-steer-dump-bos" in help_txt
        caps["no_warmup"] = "--no-warmup" in help_txt
        caps["simple_io"] = "--simple-io" in help_txt
        caps["single_turn"] = ("--single-turn" in help_txt) or (" -st," in help_txt) or (" -st " in help_txt)
        caps["no_cnv"] = "-no-cnv" in help_txt or "--no-conversation" in help_txt
    except Exception:
        pass
    _CLI_CAPS_CACHE[key] = caps
    return caps


def cli_supports_bos_dump(llama_cli: str | Path) -> bool:
    """Check (and cache) whether `llama-cli` supports `--clamp-steer-dump-bos`."""
    return bool(probe_llama_cli_caps(llama_cli)["bos_dump"])


def _classify_tensor_site(name: str) -> tuple[str, str]:
    """Return `(site_group, canonical_key)` for a matched residual-writing tensor."""
    for pat in DEFAULT_RESIDUAL_WRITE_PATTERNS:
        m = pat.match(name)
        if m:
            proj = m.group("proj")
            if proj in _PROJ_SITE_MAP:
                return _PROJ_SITE_MAP[proj]
    lower = name.lower()
    if any(tok in lower for tok in ("attn", "o_proj", "ssm", "out_proj")):
        return ("attn", name)
    if any(tok in lower for tok in ("ffn", "mlp", "down_proj")):
        return ("ffn", name)
    return ("other", name)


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
    include_decode: bool = False,
    bos_out_sdump: str | Path | None = None,
    return_bos: bool = False,
    steer_vec_path: str | Path | None = None,
    steer_mode: str | None = None,
    steer_alpha: float | None = None,
    extra_args: Sequence[str] | None = None,
    timeout_s: int = 300,
) -> np.ndarray | tuple[np.ndarray, np.ndarray | None]:
    """Run patched `llama-cli --clamp-steer-dump` over prompts and return `(N_tokens, L, D)` FP32.

    When `include_decode=True`, keeps every dumped record (prompt-end plus all generated
    decode tokens) instead of only the final record per prompt.
    When `return_bos=True` or `bos_out_sdump` is provided (and `llama-cli` supports
    `--clamp-steer-dump-bos`), also captures position-0 BOS activations at zero extra
    forward passes.
    """
    records: list[np.ndarray] = []
    bos_records: list[np.ndarray] = []
    caps = probe_llama_cli_caps(llama_cli)
    want_bos = bool(return_bos or bos_out_sdump is not None)
    use_bos = want_bos and caps["bos_dump"]
    extra = list(extra_args or [])
    extra_set = set(extra)

    auto_flags: list[str] = []
    if caps["no_warmup"] and "--no-warmup" not in extra_set:
        auto_flags.append("--no-warmup")
    if caps["simple_io"] and "--simple-io" not in extra_set:
        auto_flags.append("--simple-io")
    if caps["single_turn"] and "-st" not in extra_set and "--single-turn" not in extra_set and "-no-cnv" not in extra_set:
        auto_flags.append("-st")

    with tempfile.TemporaryDirectory(prefix="clamp_steer_dump_") as tmp:
        tmp_dir = Path(tmp)
        for idx, prompt in enumerate(prompts):
            rec_path = tmp_dir / f"prompt_{idx:05d}.sdump"
            bos_path = tmp_dir / f"bos_{idx:05d}.sdump"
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
                *auto_flags,
                "-p",
                prompt,
            ]
            if use_bos:
                cmd += ["--clamp-steer-dump-bos", str(bos_path)]
            if steer_vec_path is not None:
                cmd += ["--clamp-steer", str(steer_vec_path)]
                if steer_mode is not None:
                    cmd += ["--clamp-steer-mode", str(steer_mode)]
                if steer_alpha is not None:
                    cmd += ["--clamp-steer-alpha", str(steer_alpha)]
            cmd += extra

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
            if include_decode:
                records.append(arr)
            else:
                records.append(arr[-1:])

            if use_bos and bos_path.exists() and bos_path.stat().st_size > 0:
                bos_arr = load_sdump(bos_path)
                bos_records.append(bos_arr[:1])

    stacked = np.concatenate(records, axis=0).astype(np.float32)
    if out_sdump is not None:
        save_sdump(out_sdump, stacked, append=False)

    bos_stacked: np.ndarray | None = None
    if bos_records:
        bos_stacked = np.concatenate(bos_records, axis=0).astype(np.float32)
        if bos_out_sdump is not None:
            save_sdump(bos_out_sdump, bos_stacked, append=False)

    if return_bos:
        return stacked, bos_stacked
    return stacked


def _contrastive_u2_orth(
    pos_l: np.ndarray,
    neg_l: np.ndarray,
    u1_64: np.ndarray,
) -> np.ndarray:
    """Compute secondary direction `u2` orthogonal to `u1` via contrastive residual covariance.

    Unlike raw within-class PCA on `pos_l` (which picks up generic topic variance shared
    with `neg_l`), this maximizes `v^T (Cov(pos_orth) - Cov(neg_orth)) v` over the low-dim
    span of the centered residual activations orthogonal to `u1`.
    """
    d_model = u1_64.shape[0]
    p_c = pos_l - np.mean(pos_l, axis=0, keepdims=True)
    n_c = neg_l - np.mean(neg_l, axis=0, keepdims=True)
    p_orth = p_c - np.outer(p_c @ u1_64, u1_64)
    n_orth = n_c - np.outer(n_c @ u1_64, u1_64)

    stacked = np.vstack([p_orth, n_orth])  # (N_pos + N_neg, D)
    # Build orthonormal basis Q (D, k) for the row span using thin SVD
    _, s_all, vt = np.linalg.svd(stacked, full_matrices=False)
    keep = s_all > 1e-12
    if not np.any(keep):
        basis_idx = int(np.argmin(np.abs(u1_64)))
        u2_64 = np.zeros(d_model, dtype=np.float64)
        u2_64[basis_idx] = 1.0
        return u2_64

    q = vt[keep].T  # (D, k)
    p_proj = p_orth @ q  # (N_pos, k)
    n_proj = n_orth @ q  # (N_neg, k)
    cov_p = (p_proj.T @ p_proj) / max(1, p_proj.shape[0])
    cov_n = (n_proj.T @ n_proj) / max(1, n_proj.shape[0])
    cov_p = 0.5 * (cov_p + cov_p.T)
    cov_n = 0.5 * (cov_n + cov_n.T)

    # Whitened contrastive Rayleigh quotient: maximize (v^T cov_p v) / (v^T (cov_n + lam I) v).
    # Suppresses large variance directions shared by both classes (e.g., prompt topics) even under
    # finite-sample variance noise, while cleanly isolating positive-specific secondary axes.
    k_dim = cov_n.shape[0]
    trace_scale = float(np.trace(cov_n) + np.trace(cov_p)) / max(1, 2 * k_dim)
    lam = max(1e-6, 0.05 * trace_scale)
    eig_n, vec_n = np.linalg.eigh(cov_n)
    inv_sqrt_n = vec_n @ np.diag(1.0 / np.sqrt(np.maximum(eig_n, 0.0) + lam)) @ vec_n.T
    whitened_p = inv_sqrt_n @ cov_p @ inv_sqrt_n
    whitened_p = 0.5 * (whitened_p + whitened_p.T)
    eigvals, eigvecs = np.linalg.eigh(whitened_p)
    best_idx = int(np.argmax(eigvals))
    if float(eigvals[best_idx]) > 1e-12:
        v_sub = inv_sqrt_n @ eigvecs[:, best_idx]
        if float(np.linalg.norm(v_sub)) > 1e-12:
            return q @ v_sub

    basis_idx = int(np.argmin(np.abs(u1_64)))
    u2_64 = np.zeros(d_model, dtype=np.float64)
    u2_64[basis_idx] = 1.0
    return u2_64


def extract_from_activations(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    mode: str = "clamp-add",
    layer_range: str | None = None,
    min_cohen_d: float = 0.0,
    min_auroc: float = 0.0,
    alpha: float = 1.0,
    rank: int = 1,
    pos_acts_r2: np.ndarray | None = None,
    neg_acts_r2: np.ndarray | None = None,
) -> tuple[SteerVector, dict]:
    """Compute per-layer difference-of-means unit directions from `(N, L, D)` activation arrays.

    Supports `rank=1` (standard `.svec` v1) and `rank=2` (`.svec` v2).
    For `rank=2`:
      - If `pos_acts_r2` (activations collected while clamping `u1`) is provided, extracts `u2`
        as the orthogonalized mean difference `mu(pos_acts_r2) - mu(neg_acts_r2 or neg_acts)`
        (iterative residual extraction — captures genuine backup/secondary circuits).
      - Otherwise, uses contrastive residual covariance (`Cov(pos_orth) - Cov(neg_orth)`) so
        `u2` isolates positive-specific residual variance rather than shared topic variance.
    """
    if rank not in (1, 2):
        raise ValueError(f"rank must be 1 or 2, got {rank}")

    pos = np.asarray(pos_acts, dtype=np.float32)
    neg = np.asarray(neg_acts, dtype=np.float32)
    if pos.ndim == 4:
        pos = pos.reshape(-1, pos.shape[2], pos.shape[3])
    if neg.ndim == 4:
        neg = neg.reshape(-1, neg.shape[2], neg.shape[3])
    if pos.ndim != 3 or neg.ndim != 3:
        raise ValueError(f"activations must be 3D (N, L, D); got pos={pos.shape}, neg={neg.shape}")
    if pos.shape[1:] != neg.shape[1:]:
        raise ValueError(f"shape mismatch: pos={pos.shape[1:]} vs neg={neg.shape[1:]}")

    pos2: np.ndarray | None = None
    neg2: np.ndarray | None = None
    if pos_acts_r2 is not None:
        pos2 = np.asarray(pos_acts_r2, dtype=np.float32)
        if pos2.ndim == 4:
            pos2 = pos2.reshape(-1, pos2.shape[2], pos2.shape[3])
        if pos2.ndim != 3 or pos2.shape[1:] != pos.shape[1:]:
            raise ValueError(f"pos_acts_r2 shape {pos2.shape} incompatible with pos {pos.shape}")
        neg2 = neg if neg_acts_r2 is None else np.asarray(neg_acts_r2, dtype=np.float32)
        if neg2.ndim == 4:
            neg2 = neg2.reshape(-1, neg2.shape[2], neg2.shape[3])
        if neg2.ndim != 3 or neg2.shape[1:] != pos.shape[1:]:
            raise ValueError(f"neg_acts_r2 shape {neg2.shape} incompatible with pos {pos.shape}")

    n_layers, d_model = int(pos.shape[1]), int(pos.shape[2])
    allowed = parse_layer_range(layer_range, n_layers)

    active = np.zeros(n_layers, dtype=bool)
    tau = np.zeros(n_layers, dtype=np.float32)
    tau2 = np.zeros(n_layers, dtype=np.float32) if rank == 2 else None
    alpha_arr = np.full(n_layers, float(alpha), dtype=np.float32)
    alpha2_arr = np.full(n_layers, float(alpha), dtype=np.float32) if rank == 2 else None
    r_hat = np.zeros((n_layers, d_model), dtype=np.float32)
    r2_hat = np.zeros((n_layers, d_model), dtype=np.float32) if rank == 2 else None
    layer_stats: list[dict] = []
    u2_method = (
        "none"
        if rank == 1
        else ("iterative-residual" if pos2 is not None else "contrastive-residual-cov")
    )

    for layer in range(n_layers):
        pos_l = pos[:, layer, :].astype(np.float64)
        neg_l = neg[:, layer, :].astype(np.float64)
        mu_pos = np.mean(pos_l, axis=0)
        mu_neg = np.mean(neg_l, axis=0)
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

        u1_64 = diff / norm
        unit = u1_64.astype(np.float32)
        s_pos = pos[:, layer, :] @ unit
        s_neg = neg[:, layer, :] @ unit
        auroc = compute_auroc(s_pos, s_neg)
        cohen_d = compute_cohen_d(s_pos, s_neg)

        is_act = (layer in allowed) and (auroc >= min_auroc) and (cohen_d >= min_cohen_d)
        row_stat: dict = {
            "layer": layer,
            "active": bool(is_act),
            "diff_norm": norm,
            "auroc": auroc,
            "cohen_d": cohen_d,
            "mean_pos": float(np.mean(s_pos)),
            "mean_neg": float(np.mean(s_neg)),
        }
        if is_act:
            if rank == 2:
                assert r2_hat is not None
                if pos2 is not None and neg2 is not None:
                    diff2_raw = (
                        np.mean(pos2[:, layer, :].astype(np.float64), axis=0)
                        - np.mean(neg2[:, layer, :].astype(np.float64), axis=0)
                    )
                    diff2_orth = diff2_raw - float(np.dot(diff2_raw, u1_64)) * u1_64
                    norm2 = float(np.linalg.norm(diff2_orth))
                    if norm2 > 1e-12:
                        u2_64 = diff2_orth / norm2
                    else:
                        u2_64 = _contrastive_u2_orth(pos_l, neg_l, u1_64)
                else:
                    u2_64 = _contrastive_u2_orth(pos_l, neg_l, u1_64)

                u1_f32, u2_f32 = gram_schmidt_r2_fp64(u1_64, u2_64)
                active[layer] = True
                r_hat[layer] = u1_f32
                r2_hat[layer] = u2_f32

                eval_p2 = pos2[:, layer, :] if pos2 is not None else pos[:, layer, :]
                eval_n2 = neg2[:, layer, :] if neg2 is not None else neg[:, layer, :]
                s2_pos = eval_p2 @ u2_f32
                s2_neg = eval_n2 @ u2_f32
                row_stat["u2_auroc"] = compute_auroc(s2_pos, s2_neg)
                row_stat["u2_cohen_d"] = compute_cohen_d(s2_pos, s2_neg)
            else:
                active[layer] = True
                r_hat[layer] = unit

        layer_stats.append(row_stat)

    vec = SteerVector(
        n_layers=n_layers,
        d_model=d_model,
        default_mode=mode,
        active=active,
        tau=tau,
        alpha=alpha_arr,
        r_hat=r_hat,
        rank=rank,
        tau2=tau2,
        alpha2=alpha2_arr,
        r2_hat=r2_hat,
        version=SVEC_VERSION_V2 if (rank == 2 or mode == "joint-sub") else 1,
    )
    report = {
        "method": "from-prompts",
        "rank": rank,
        "u2_method": u2_method,
        "n_pos": int(pos.shape[0]),
        "n_neg": int(neg.shape[0]),
        "n_layers": n_layers,
        "d_model": d_model,
        "n_active": vec.n_active,
        "default_mode": mode,
        "layers": layer_stats,
    }
    return vec, report


def build_pass1_clamp_svec(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    layer_range: str | None = None,
    min_auroc: float = 0.65,
) -> SteerVector:
    """Build a temporary rank-1 zero-FP `clamp-sub` vector from Pass 1 dumps for iterative `u2`."""
    vec1, _ = extract_from_activations(
        pos_acts=pos_acts,
        neg_acts=neg_acts,
        mode="clamp-sub",
        layer_range=layer_range,
        min_auroc=min_auroc,
        alpha=1.0,
        rank=1,
    )
    # Fit quick zero-FP tau above neg_acts so clamping removes u1 on triggers while leaving neg clean.
    tau = np.zeros(vec1.n_layers, dtype=np.float32)
    for layer in vec1.active_indices:
        r = vec1.r_hat[layer]
        s_neg = neg_acts[:, layer, :] @ r
        max_neg = np.float32(np.max(s_neg))
        tau[layer] = np.nextafter(max_neg, np.float32(np.inf))
    return SteerVector(
        n_layers=vec1.n_layers,
        d_model=vec1.d_model,
        default_mode="clamp-sub",
        active=vec1.active.copy(),
        tau=tau,
        alpha=np.ones(vec1.n_layers, dtype=np.float32),
        r_hat=vec1.r_hat.copy(),
        rank=1,
    )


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
    rank: int = 1,
    iterative_r2: bool = True,
    save_dumps_dir: str | Path | None = None,
    extra_args: Sequence[str] | None = None,
) -> tuple[SteerVector, dict]:
    """Extract `.svec` from positive/negative prompt files or pre-dumped `.sdump`/`.npy` files."""
    pos_p = Path(positive_path)
    neg_p = Path(negative_path)
    pos_is_text = not (pos_p.is_dir() or pos_p.suffix in (".sdump", ".npy"))
    pos_prompts: list[str] | None = None

    def _load_or_dump(p: Path, label: str) -> np.ndarray:
        nonlocal pos_prompts
        if p.is_dir() or p.suffix in (".sdump", ".npy"):
            return load_sdump(p)
        if model_path is None:
            raise ValueError(
                f"model_path (-m) is required when extracting from prompt text file {p}"
            )
        prompts = load_prompts(p)
        if label == "positive":
            pos_prompts = prompts
        dump_out = Path(save_dumps_dir) / f"{label}.sdump" if save_dumps_dir else None
        out = collect_residual_dumps(
            prompts=prompts,
            model_path=model_path,
            llama_cli=llama_cli,
            out_sdump=dump_out,
            extra_args=extra_args,
        )
        assert isinstance(out, np.ndarray)
        return out

    pos_acts = _load_or_dump(pos_p, "positive")
    neg_acts = _load_or_dump(neg_p, "negative")

    pos_acts_r2: np.ndarray | None = None
    if rank == 2 and iterative_r2 and pos_is_text and pos_prompts is not None and model_path is not None:
        pass1_vec = build_pass1_clamp_svec(pos_acts, neg_acts, layer_range=layer_range)
        if pass1_vec.n_active > 0:
            with tempfile.TemporaryDirectory(prefix="clamp_steer_r2_") as tmp_r2:
                tmp_svec = Path(tmp_r2) / "pass1_u1.svec"
                save_svec(tmp_svec, pass1_vec)
                dump_out_r2 = (
                    Path(save_dumps_dir) / "positive_pass2_r2.sdump" if save_dumps_dir else None
                )
                r2_out = collect_residual_dumps(
                    prompts=pos_prompts,
                    model_path=model_path,
                    llama_cli=llama_cli,
                    out_sdump=dump_out_r2,
                    steer_vec_path=tmp_svec,
                    steer_mode="clamp-sub",
                    steer_alpha=1.0,
                    extra_args=extra_args,
                )
                assert isinstance(r2_out, np.ndarray)
                pos_acts_r2 = r2_out

    vec, report = extract_from_activations(
        pos_acts=pos_acts,
        neg_acts=neg_acts,
        mode=mode,
        layer_range=layer_range,
        min_cohen_d=min_cohen_d,
        min_auroc=min_auroc,
        alpha=alpha,
        rank=rank,
        pos_acts_r2=pos_acts_r2,
        neg_acts_r2=neg_acts if pos_acts_r2 is not None else None,
    )
    if out_path is not None:
        save_svec(out_path, vec)
    return vec, report


def matrix_free_rank1_svd(
    deltas: Sequence[np.ndarray],
    n_iters: int = 16,
    tol: float = 1e-7,
    col_chunk: int = 8192,
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Compute top left singular vector of horizontal concat `[DeltaW_1, ..., DeltaW_M]`.

    Never materializes the `[d_model, d_model]` Gram matrix `DeltaW @ DeltaW.T`.
    Uses streaming column chunks in FP32 BLAS with FP64 accumulation and normalization.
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

    for m in deltas:
        cols = m.shape[1]
        for c0 in range(0, cols, col_chunk):
            block = np.asarray(m[:, c0 : c0 + col_chunk], dtype=np.float32)
            frob_sq += float(np.sum(block, dtype=np.float64) * 0.0 + np.einsum("ij,ij->", block, block, optimize=True))
            g = rng.standard_normal(block.shape[1]).astype(np.float32)
            u += (block @ g).astype(np.float64)

    if frob_sq <= 0.0:
        return np.zeros(d_model, dtype=np.float32), 0.0, 0.0

    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-15:
        u = rng.standard_normal(d_model)
        u_norm = float(np.linalg.norm(u))
    u /= u_norm

    sigma_sq = 0.0
    for _ in range(n_iters):
        u_f32 = u.astype(np.float32)
        u_next = np.zeros(d_model, dtype=np.float64)
        for m in deltas:
            cols = m.shape[1]
            for c0 in range(0, cols, col_chunk):
                block = np.asarray(m[:, c0 : c0 + col_chunk], dtype=np.float32)
                v = block.T @ u_f32
                u_next += (block @ v).astype(np.float64)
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


def matrix_free_rank2_svd(
    deltas: Sequence[np.ndarray],
    n_iters: int = 16,
    tol: float = 1e-7,
    col_chunk: int = 8192,
    seed: int = 0,
    oversample: int = 4,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
    """Compute top-2 orthonormal left singular vectors of `[DeltaW_1, ..., DeltaW_M]`."""
    if not deltas:
        raise ValueError("deltas must be non-empty")
    d_model = int(deltas[0].shape[0])
    if d_model < 2:
        raise ValueError(f"rank-2 SVD requires d_model >= 2, got {d_model}")
    for m in deltas:
        if m.ndim != 2 or m.shape[0] != d_model:
            raise ValueError(f"all delta matrices must be 2D with {d_model} rows, got {m.shape}")

    block_k = min(d_model, 2 + max(oversample, 2))
    frob_sq = 0.0
    rng = np.random.default_rng(seed)
    y = np.zeros((d_model, block_k), dtype=np.float64)

    for m in deltas:
        cols = m.shape[1]
        for c0 in range(0, cols, col_chunk):
            block = np.asarray(m[:, c0 : c0 + col_chunk], dtype=np.float32)
            frob_sq += float(np.einsum("ij,ij->", block, block, optimize=True))
            g = rng.standard_normal((block.shape[1], block_k)).astype(np.float32)
            y += (block @ g).astype(np.float64)

    if frob_sq <= 0.0:
        z = np.zeros(d_model, dtype=np.float32)
        return z, z.copy(), 0.0, 0.0, 0.0, 0.0, 0.0

    if float(np.linalg.norm(y)) < 1e-15:
        y = rng.standard_normal((d_model, block_k))
    q, _ = np.linalg.qr(y, mode="reduced")

    for _ in range(n_iters):
        q_f32 = np.ascontiguousarray(q, dtype=np.float32)
        y_next = np.zeros((d_model, block_k), dtype=np.float64)
        for m in deltas:
            cols = m.shape[1]
            for c0 in range(0, cols, col_chunk):
                block = np.asarray(m[:, c0 : c0 + col_chunk], dtype=np.float32)
                v = block.T @ q_f32
                y_next += (block @ v).astype(np.float64)
        if float(np.linalg.norm(y_next)) <= 0.0:
            break
        q_new, _ = np.linalg.qr(y_next, mode="reduced")
        sv_overlap = np.linalg.svd(q_new[:, :2].T @ q[:, :2], compute_uv=False)
        q = q_new
        if float(np.min(sv_overlap)) > 1.0 - tol:
            break

    q_f32 = np.ascontiguousarray(q, dtype=np.float32)
    gram_small = np.zeros((block_k, block_k), dtype=np.float64)
    for m in deltas:
        cols = m.shape[1]
        for c0 in range(0, cols, col_chunk):
            block = np.asarray(m[:, c0 : c0 + col_chunk], dtype=np.float32)
            v = (block.T @ q_f32).astype(np.float64)
            gram_small += v.T @ v

    eigvals, eigvecs = np.linalg.eigh(gram_small)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    u_pair = q @ eigvecs[:, :2]
    sigma_1 = float(np.sqrt(eigvals[0]))
    sigma_2 = float(np.sqrt(eigvals[1]))
    e1 = min(1.0, float(eigvals[0] / frob_sq))
    e2 = min(1.0, float(eigvals[1] / frob_sq))
    cum_e2 = min(1.0, float((eigvals[0] + eigvals[1]) / frob_sq))

    if sigma_1 <= 0.0:
        z = np.zeros(d_model, dtype=np.float32)
        return z, z.copy(), 0.0, 0.0, 0.0, 0.0, 0.0

    u1_f32, u2_f32 = gram_schmidt_r2_fp64(u_pair[:, 0], u_pair[:, 1])
    return u1_f32, u2_f32, sigma_1, sigma_2, e1, e2, cum_e2


def _match_residual_tensors(
    store: WeightStore,
    custom_pattern: str | None = None,
    sites: str = "both",
) -> dict[int, list[str]]:
    if sites not in ("both", "attn", "ffn"):
        raise ValueError(f"sites must be 'both', 'attn', or 'ffn', got {sites!r}")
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
                site_group, _ = _classify_tensor_site(name)
                if sites != "both" and site_group != sites:
                    break
                layer = int(m.group("layer"))
                by_layer.setdefault(layer, []).append(name)
                break
    for layer in by_layer:
        by_layer[layer].sort()
    return by_layer


def _pair_layer_tensors(
    base_names: list[str],
    mod_names: list[str],
    mod_store: WeightStore,
) -> list[tuple[str, str, str]]:
    """Pair base & modified tensors per layer (supports same-format AND GGUF<->Safetensors)."""
    pairs: list[tuple[str, str, str]] = []
    mod_by_canon: dict[str, str] = {}
    for mn in mod_names:
        _site, canon = _classify_tensor_site(mn)
        mod_by_canon.setdefault(canon, mn)

    for bn in base_names:
        site, canon = _classify_tensor_site(bn)
        if bn in mod_store:
            pairs.append((bn, bn, site))
        elif canon in mod_by_canon:
            pairs.append((bn, mod_by_canon[canon], site))
    return pairs


def extract_from_diff(
    base_path: str | Path,
    modified_path: str | Path,
    out_path: str | Path | None = None,
    mode: str | None = None,
    tensor_pattern: str | None = None,
    sites: str = "both",
    min_diff_norm: float = 1e-5,
    min_rank1_energy: float = 0.0,
    layer_range: str | None = None,
    alpha: float = 1.0,
    rank: int = 1,
    n_iters: int = 24,
    align_adjacent_signs: bool = True,
) -> tuple[SteerVector, dict]:
    """Zero-inference matrix-free rank-1 or rank-2 SVD of `DeltaW = W_base - W_mod` per layer.

    Supports local files/dirs AND remote `hf://...` / `https://...` URLs via HTTP Range
    streaming (fetching only headers and matched residual-writing projections into RAM,
    saving 0 bytes of full checkpoints to disk). Also supports cross-format diffs (e.g.
    local GGUF vs remote Safetensors) and per-site filtering (`both`, `attn`, `ffn`).
    """
    if rank not in (1, 2):
        raise ValueError(f"rank must be 1 or 2, got {rank}")

    eff_mode = mode if mode is not None else ("joint-sub" if rank == 2 else "clamp-sub")

    base_store = open_weights(base_path)
    mod_store = open_weights(modified_path)

    base_layers = _match_residual_tensors(base_store, custom_pattern=tensor_pattern, sites=sites)
    mod_layers = _match_residual_tensors(mod_store, custom_pattern=tensor_pattern, sites=sites)
    if not base_layers:
        raise ValueError(
            "no residual-writing projection tensors matched in base checkpoint; "
            "pass --tensor-pattern with a named (?P<layer>\\d+) group"
        )

    n_layers = max(base_layers.keys()) + 1
    sample_name = base_layers[min(base_layers.keys())][0]
    sample_spec = base_store.get_spec(sample_name)
    if len(sample_spec.shape) != 2:
        raise ValueError(f"expected 2D projection tensor for {sample_name}, got {sample_spec.shape}")
    d_model = int(sample_spec.shape[0])
    allowed = parse_layer_range(layer_range, n_layers)

    active = np.zeros(n_layers, dtype=bool)
    tau = np.zeros(n_layers, dtype=np.float32)
    tau2 = np.zeros(n_layers, dtype=np.float32) if rank == 2 else None
    alpha_arr = np.full(n_layers, float(alpha), dtype=np.float32)
    alpha2_arr = np.full(n_layers, float(alpha), dtype=np.float32) if rank == 2 else None
    r_hat = np.zeros((n_layers, d_model), dtype=np.float32)
    r2_hat = np.zeros((n_layers, d_model), dtype=np.float32) if rank == 2 else None
    layer_stats: list[dict] = []
    prev_u: np.ndarray | None = None
    prev_u2: np.ndarray | None = None

    for layer in range(n_layers):
        pairs = _pair_layer_tensors(
            base_layers.get(layer, []),
            mod_layers.get(layer, []),
            mod_store,
        )
        names = [bn for bn, _mn, _site in pairs]
        if not pairs or layer not in allowed:
            entry: dict = {
                "layer": layer,
                "active": False,
                "tensors": names,
                "site_frob_norm": {"attn": 0.0, "ffn": 0.0},
                "sigma_1": 0.0,
                "rank1_energy": 0.0,
            }
            if rank == 2:
                entry.update({"sigma_2": 0.0, "rank2_energy": 0.0, "cum_rank2_energy": 0.0})
            layer_stats.append(entry)
            continue

        deltas: list[np.ndarray] = []
        site_frob_sq: dict[str, float] = {"attn": 0.0, "ffn": 0.0}
        for bn, mn, site in pairs:
            w_base = base_store.read_f32(bn)
            w_mod = mod_store.read_f32(mn)
            if w_base.shape != w_mod.shape:
                raise ValueError(
                    f"shape mismatch for {bn} vs {mn}: base={w_base.shape} vs mod={w_mod.shape}"
                )
            if w_base.ndim != 2 or w_base.shape[0] != d_model:
                continue
            w_base -= w_mod
            del w_mod
            frob_sq = float(np.sum(w_base.astype(np.float64) ** 2))
            site_frob_sq[site] = site_frob_sq.get(site, 0.0) + frob_sq
            deltas.append(w_base)

        site_frob = {k: float(np.sqrt(v)) for k, v in site_frob_sq.items()}

        if not deltas:
            entry = {
                "layer": layer,
                "active": False,
                "tensors": names,
                "site_frob_norm": site_frob,
                "sigma_1": 0.0,
                "rank1_energy": 0.0,
            }
            if rank == 2:
                entry.update({"sigma_2": 0.0, "rank2_energy": 0.0, "cum_rank2_energy": 0.0})
            layer_stats.append(entry)
            continue

        if rank == 2:
            assert r2_hat is not None
            u1, u2, sigma_1, sigma_2, e1, e2, cum_e2 = matrix_free_rank2_svd(
                deltas, n_iters=n_iters, seed=layer
            )
            deltas.clear()
            is_act = (sigma_1 >= min_diff_norm) and (cum_e2 >= min_rank1_energy)
            if is_act:
                if align_adjacent_signs and prev_u is not None:
                    if float(np.dot(u1.astype(np.float64), prev_u.astype(np.float64))) < 0.0:
                        u1 = -u1
                if align_adjacent_signs and prev_u2 is not None:
                    if float(np.dot(u2.astype(np.float64), prev_u2.astype(np.float64))) < 0.0:
                        u2 = -u2
                u1, u2 = gram_schmidt_r2_fp64(u1, u2)
                prev_u = u1
                prev_u2 = u2
                active[layer] = True
                r_hat[layer] = u1
                r2_hat[layer] = u2
            layer_stats.append(
                {
                    "layer": layer,
                    "active": bool(is_act),
                    "tensors": names,
                    "site_frob_norm": site_frob,
                    "sigma_1": sigma_1,
                    "sigma_2": sigma_2,
                    "rank1_energy": e1,
                    "rank2_energy": e2,
                    "cum_rank2_energy": cum_e2,
                }
            )
        else:
            u, sigma_1, rank1_energy = matrix_free_rank1_svd(deltas, n_iters=n_iters, seed=layer)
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
                    "site_frob_norm": site_frob,
                    "sigma_1": sigma_1,
                    "rank1_energy": rank1_energy,
                }
            )

    vec = SteerVector(
        n_layers=n_layers,
        d_model=d_model,
        default_mode=eff_mode,
        active=active,
        tau=tau,
        alpha=alpha_arr,
        r_hat=r_hat,
        rank=rank,
        tau2=tau2,
        alpha2=alpha2_arr,
        r2_hat=r2_hat,
        version=SVEC_VERSION_V2 if (rank == 2 or eff_mode == "joint-sub") else 1,
    )
    if out_path is not None:
        save_svec(out_path, vec)

    report = {
        "method": "from-diff",
        "rank": rank,
        "sites": sites,
        "base_format": base_store.format_name,
        "modified_format": mod_store.format_name,
        "base_transfer": base_store.transfer_stats(),
        "modified_transfer": mod_store.transfer_stats(),
        "n_layers": n_layers,
        "d_model": d_model,
        "n_active": vec.n_active,
        "default_mode": eff_mode,
        "sign_note": (
            "SVD recovers directions up to +-1 sign (or 2D in-plane rotation for rank=2). "
            "Run `clamp-steer calibrate` with decode-inclusive normal/trigger dumps to orient and fit thresholds."
        ),
        "layers": layer_stats,
    }
    return vec, report
