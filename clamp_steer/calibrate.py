"""Per-layer threshold (`tau_l`) calibration and sign orientation for `.svec` files.

Fits per-layer activation thresholds from `normal` vs `trigger` residual dumps
so normal prompts stay at 0% false triggers (zero writes, bit-exact 0 diff)
while trigger prompts reliably cross `tau_l`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .extract import (
    collect_residual_dumps,
    compute_auroc,
    compute_cohen_d,
    load_prompts,
    parse_layer_range,
)
from .format import SteerVector, load_sdump, load_svec, save_svec


def orthogonalize_against_bos(
    r_hat: np.ndarray,
    bos_acts: np.ndarray,
    active: np.ndarray | None = None,
    eps: float = 1e-12,
) -> tuple[np.ndarray, list[dict]]:
    """Project out the position-0 BOS attention-sink direction offline (zero runtime cost).

    Modern LLMs with massive activations (Sun et al., 2024) exhibit huge position-0
    BOS outliers (e.g. ||h_BOS||_2 = 22,701.9 in Qwen3-8B). Even a small alignment
    between r_hat and h_BOS yields dot(h_BOS, r_hat) >> tau_l and triggers the clamp
    on token 0 of every prompt. Computing:
        b_hat[l]  = h_BOS[l] / ||h_BOS[l]||_2
        r_orth[l] = normalize(r[l] - (r[l] . b_hat[l]) * b_hat[l])
    drops |dot(h_BOS, r_hat)| by ~10^7x (e.g. 4,743.58 -> 0.000103 on Qwen3-8B)
    and restores 12/12 coding bit-exactness with zero runtime overhead.
    """
    r = np.asarray(r_hat, dtype=np.float32)
    bos = np.asarray(bos_acts, dtype=np.float32)
    if bos.ndim == 3:
        bos_mean = np.mean(bos.astype(np.float64), axis=0)
    elif bos.ndim == 2:
        bos_mean = bos.astype(np.float64)
    else:
        raise ValueError(f"bos_acts must have shape (L, D) or (N, L, D), got {bos.shape}")

    if bos_mean.shape != r.shape:
        raise ValueError(f"bos_acts shape {bos_mean.shape} != r_hat shape {r.shape}")

    n_layers = r.shape[0]
    mask = np.ones(n_layers, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    out = r.copy()
    stats: list[dict] = []

    for layer in range(n_layers):
        if not bool(mask[layer]):
            stats.append({"layer": layer, "bos_dot_before": 0.0, "bos_dot_after": 0.0})
            continue
        h_bos = bos_mean[layer]
        b_norm = float(np.linalg.norm(h_bos))
        r_l = out[layer].astype(np.float64)
        if b_norm < eps or float(np.linalg.norm(r_l)) < eps:
            stats.append({"layer": layer, "bos_dot_before": 0.0, "bos_dot_after": 0.0})
            continue
        b_hat = h_bos / b_norm
        dot_before = float(np.dot(h_bos, r_l))
        proj = float(np.dot(r_l, b_hat))
        r_orth = r_l - proj * b_hat
        orth_norm = float(np.linalg.norm(r_orth))
        if orth_norm < eps:
            raise ValueError(
                f"layer {layer} direction is collinear with BOS sink vector (orth_norm={orth_norm})"
            )
        r_orth_f32 = (r_orth / orth_norm).astype(np.float32)
        dot_after = float(np.dot(h_bos.astype(np.float32), r_orth_f32))
        out[layer] = r_orth_f32
        stats.append(
            {
                "layer": layer,
                "bos_norm": b_norm,
                "bos_dot_before": dot_before,
                "bos_dot_after": dot_after,
            }
        )

    return out, stats


def calibrate_activations(
    vec: SteerVector,
    normal_acts: np.ndarray,
    trigger_acts: np.ndarray,
    mode: str | None = None,
    safety_margin: float = 0.25,
    method: str = "zero-fp",
    normal_quantile: float = 99.0,
    orient: bool = True,
    min_auroc: float = 0.0,
    min_cohen_d: float = 0.0,
    keep_active: bool = False,
    layer_range: str | None = None,
    alpha: float | None = None,
    bos_acts: np.ndarray | None = None,
) -> tuple[SteerVector, dict]:
    """Fit per-layer `tau_l` (and optionally orient `r_hat[l]` signs) on `(N, L, D)` arrays.

    Methods:
      - `zero-fp` (default): sets `tau_l` strictly above `max(s_normal)` so every
        normal calibration prompt has 0% false trigger rate. When `p10(s_trigger) > max(s_normal)`,
        places `tau_l = max(s_normal) + safety_margin * (p10(s_trigger) - max(s_normal))`.
        Otherwise uses `max(s_normal) + max(safety_margin, 1e-3) * max(std(s_normal), 1e-3)`.
      - `quantile`: sets `tau_l = percentile(s_normal, normal_quantile) + safety_margin * std(s_normal)`.
    """
    norm = np.asarray(normal_acts, dtype=np.float32)
    trig = np.asarray(trigger_acts, dtype=np.float32)
    if norm.ndim != 3 or trig.ndim != 3:
        raise ValueError(f"activations must be 3D (N, L, D); got normal={norm.shape}, trigger={trig.shape}")
    if norm.shape[1:] != (vec.n_layers, vec.d_model):
        raise ValueError(
            f"normal activation shape {norm.shape[1:]} != vec {(vec.n_layers, vec.d_model)}"
        )
    if trig.shape[1:] != (vec.n_layers, vec.d_model):
        raise ValueError(
            f"trigger activation shape {trig.shape[1:]} != vec {(vec.n_layers, vec.d_model)}"
        )
    if method not in ("zero-fp", "quantile"):
        raise ValueError(f"method must be 'zero-fp' or 'quantile', got {method!r}")
    if safety_margin < 0.0:
        raise ValueError(f"safety_margin must be >= 0, got {safety_margin}")

    allowed = parse_layer_range(layer_range, vec.n_layers)

    out_active = vec.active.copy()
    out_tau = vec.tau.copy()
    out_alpha = (
        np.full(vec.n_layers, float(alpha), dtype=np.float32)
        if alpha is not None
        else vec.alpha.copy()
    )
    out_r = vec.r_hat.copy()

    bos_stats: list[dict] | None = None
    if bos_acts is not None:
        out_r, bos_stats = orthogonalize_against_bos(out_r, bos_acts, active=out_active)

    layer_reports: list[dict] = []
    n_flipped = 0

    for layer in range(vec.n_layers):
        if not bool(vec.active[layer]) or layer not in allowed:
            if layer not in allowed:
                out_active[layer] = False
                out_r[layer] = 0.0
            layer_reports.append(
                {
                    "layer": layer,
                    "active": False,
                    "flipped": False,
                    "tau": float(out_tau[layer]),
                    "auroc": None,
                    "cohen_d": None,
                    "normal_fp_rate": 0.0,
                    "trigger_hit_rate": 0.0,
                }
            )
            continue

        r = out_r[layer].astype(np.float32, copy=True)
        s_norm = (norm[:, layer, :] @ r).astype(np.float64)
        s_trig = (trig[:, layer, :] @ r).astype(np.float64)

        flipped = False
        if orient and float(np.mean(s_trig)) < float(np.mean(s_norm)):
            r = -r
            s_norm = -s_norm
            s_trig = -s_trig
            out_r[layer] = r
            flipped = True
            n_flipped += 1

        max_norm = float(np.max(s_norm))
        std_norm = float(np.std(s_norm, ddof=1)) if s_norm.size > 1 else 0.0
        p10_trig = float(np.percentile(s_trig, 10))
        auroc = compute_auroc(s_trig, s_norm)
        cohen_d = compute_cohen_d(s_trig, s_norm)

        if method == "zero-fp":
            gap = p10_trig - max_norm
            if gap > 0.0:
                tau_val = max_norm + safety_margin * gap
            else:
                tau_val = max_norm + max(safety_margin, 1e-3) * max(std_norm, 1e-3)
            # Guarantee strict `s_norm <= tau_f32` in IEEE float32 (zero false triggers).
            tau_f32 = np.float32(tau_val)
            max_norm_f32 = np.float32(np.max(norm[:, layer, :] @ r))
            if tau_f32 <= max_norm_f32:
                tau_f32 = np.nextafter(max_norm_f32, np.float32(np.inf))
        else:
            q_val = float(np.percentile(s_norm, normal_quantile))
            tau_f32 = np.float32(q_val + safety_margin * max(std_norm, 1e-3))

        # Evaluate hit rates using the exact float32 dot + threshold comparison used on device.
        s_norm_f32 = norm[:, layer, :] @ r
        s_trig_f32 = trig[:, layer, :] @ r
        fp_rate = float(np.mean(s_norm_f32 > tau_f32))
        hit_rate = float(np.mean(s_trig_f32 > tau_f32))

        keep = True
        if not keep_active:
            keep = (auroc >= min_auroc) and (cohen_d >= min_cohen_d) and (hit_rate > 0.0)

        out_active[layer] = keep
        out_tau[layer] = tau_f32
        if not keep:
            out_r[layer] = 0.0

        layer_reports.append(
            {
                "layer": layer,
                "active": bool(keep),
                "flipped": flipped,
                "tau": float(tau_f32),
                "max_normal": max_norm,
                "mean_normal": float(np.mean(s_norm)),
                "p10_trigger": p10_trig,
                "mean_trigger": float(np.mean(s_trig)),
                "auroc": auroc,
                "cohen_d": cohen_d,
                "normal_fp_rate": fp_rate,
                "trigger_hit_rate": hit_rate,
            }
        )

    calibrated = SteerVector(
        n_layers=vec.n_layers,
        d_model=vec.d_model,
        default_mode=vec.default_mode if mode is None else mode,
        active=out_active,
        tau=out_tau,
        alpha=out_alpha,
        r_hat=out_r,
        flags=vec.flags,
    )

    active_rows = [row for row in layer_reports if row["active"]]
    report = {
        "n_normal": int(norm.shape[0]),
        "n_trigger": int(trig.shape[0]),
        "n_layers": vec.n_layers,
        "n_active_before": vec.n_active,
        "n_active_after": calibrated.n_active,
        "n_flipped": n_flipped,
        "method": method,
        "safety_margin": safety_margin,
        "max_normal_fp_rate": max((r["normal_fp_rate"] for r in active_rows), default=0.0),
        "mean_trigger_hit_rate": (
            float(np.mean([r["trigger_hit_rate"] for r in active_rows])) if active_rows else 0.0
        ),
        "mean_auroc": (
            float(np.mean([r["auroc"] for r in active_rows if r["auroc"] is not None]))
            if active_rows
            else 0.0
        ),
        "bos_orthogonalized": bos_stats is not None,
        "bos_max_abs_dot_before": (
            max((abs(b["bos_dot_before"]) for b in bos_stats), default=0.0)
            if bos_stats is not None
            else None
        ),
        "bos_max_abs_dot_after": (
            max((abs(b["bos_dot_after"]) for b in bos_stats), default=0.0)
            if bos_stats is not None
            else None
        ),
        "layers": layer_reports,
    }
    return calibrated, report


def calibrate_svec(
    in_path: str | Path,
    out_path: str | Path,
    normal_path: str | Path,
    trigger_path: str | Path,
    model_path: str | Path | None = None,
    llama_cli: str | Path = "llama-cli",
    mode: str | None = None,
    safety_margin: float = 0.25,
    method: str = "zero-fp",
    normal_quantile: float = 99.0,
    orient: bool = True,
    min_auroc: float = 0.0,
    min_cohen_d: float = 0.0,
    keep_active: bool = False,
    layer_range: str | None = None,
    alpha: float | None = None,
    bos_vec_path: str | Path | None = None,
    save_dumps_dir: str | Path | None = None,
    extra_args: Sequence[str] | None = None,
) -> tuple[SteerVector, dict]:
    """Load an `.svec`, calibrate `tau_l` from normal/trigger dumps or prompt files, and save."""
    vec = load_svec(in_path)

    def _load_or_dump(p: Path, label: str) -> np.ndarray:
        if p.is_dir() or p.suffix in (".sdump", ".npy"):
            return load_sdump(p)
        if model_path is None:
            raise ValueError(
                f"model_path (-m) is required when calibrating from prompt text file {p}"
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

    norm_acts = _load_or_dump(Path(normal_path), "normal")
    trig_acts = _load_or_dump(Path(trigger_path), "trigger")
    bos_acts = load_sdump(bos_vec_path) if bos_vec_path is not None else None
    calibrated, report = calibrate_activations(
        vec=vec,
        normal_acts=norm_acts,
        trigger_acts=trig_acts,
        mode=mode,
        safety_margin=safety_margin,
        method=method,
        normal_quantile=normal_quantile,
        orient=orient,
        min_auroc=min_auroc,
        min_cohen_d=min_cohen_d,
        keep_active=keep_active,
        layer_range=layer_range,
        alpha=alpha,
        bos_acts=bos_acts,
    )
    save_svec(out_path, calibrated)
    return calibrated, report
