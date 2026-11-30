"""Per-layer threshold (`tau_l`) calibration, sign orientation, and Rank-2 joint calibration.

Fits per-layer activation thresholds from `normal` (ideally decode-inclusive, covering
both prompt-end and generated coding/thinking tokens under the target system prompt)
vs `trigger` residual dumps so normal tokens stay at 0% false triggers (zero writes,
bit-exact 0 diff) while trigger prompts reliably cross `tau_l`.
"""

from __future__ import annotations

import math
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
from .format import (
    SVEC_VERSION_V2,
    SteerVector,
    gram_schmidt_r2_fp64,
    load_sdump,
    load_svec,
    save_svec,
)


def _normalize_acts_3d(
    acts: np.ndarray,
    n_layers: int,
    d_model: int,
    label: str,
) -> np.ndarray:
    """Normalize `(N_tokens, L, D)` or `(N_prompts, T_tokens, L, D)` activation arrays to 3D FP32."""
    arr = np.asarray(acts, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr.reshape(-1, arr.shape[2], arr.shape[3])
    elif arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(
            f"{label} activations must have shape (N_tokens, L, D) or (N_prompts, T, L, D); "
            f"got {arr.shape}"
        )
    if arr.shape[1:] != (n_layers, d_model):
        raise ValueError(
            f"{label} activation shape {arr.shape[1:]} != vec {(n_layers, d_model)}"
        )
    if arr.shape[0] < 1:
        raise ValueError(f"{label} activations must contain at least 1 token")
    return arr


STEERING_PROFILES: dict[str, dict] = {
    "surgical": {
        "method": "zero-fp",
        "safety_margin": 0.35,
        "normal_quantile": 100.0,
        "min_tau": 0.02,
        "ramp_frac": 0.50,
        "min_ramp_width": 0.15,
        "mode_r2": "joint-sub",
        "mode_r1": None,
        "description": "Strict zero-FP clamp (h_max + 0.35*gap, 0.50x ramp): ~99.6% normal tokens bit-exact untouched.",
    },
    "balanced": {
        "method": "quantile",
        "safety_margin": 0.05,
        "normal_quantile": 99.0,
        "min_tau": 0.02,
        "ramp_frac": 0.50,
        "min_ramp_width": 0.15,
        "mode_r2": "joint-sub",
        "mode_r1": None,
        "description": "Midway clamp (h_p99 + 0.05*gap, 0.50x ramp): ~97.5-98.3% normal tokens bit-exact, surges hard when pushed.",
    },
    "strong": {
        "method": "quantile",
        "safety_margin": 0.0,
        "normal_quantile": 85.0,
        "min_tau": 0.02,
        "ramp_frac": 0.20,
        "min_ramp_width": 0.10,
        "mode_r2": "joint-sub",
        "mode_r1": None,
        "description": "Strong clamp (max(h_p85, 0.02), fast 0.20x ramp): ~85-91% whole-model sublayers pure, wakes up deep layers fast.",
    },
    "linear": {
        "method": "linear",
        "safety_margin": 0.0,
        "normal_quantile": 0.0,
        "min_tau": 0.0,
        "ramp_frac": 0.0,
        "min_ramp_width": 0.0,
        "mode_r2": "linear-sub",
        "mode_r1": "linear-sub",
        "description": "Unconditional linear projection (tau=0): 100% of tokens steered, exact 1:1 static weight-edit equivalence.",
    },
}


def resolve_steering_profile(
    profile: str | None,
    rank: int,
    default_mode: str,
    mode: str | None,
    method: str,
    safety_margin: float,
    normal_quantile: float,
    min_tau: float | None,
    ramp_frac: float = 0.50,
    min_ramp_width: float = 0.15,
) -> tuple[str | None, str, float, float, float | None, float, float]:
    """Resolve an optional named gradient profile (`surgical`, `balanced`, `strong`, `linear`)."""
    if profile is None:
        return mode, method, safety_margin, normal_quantile, min_tau, ramp_frac, min_ramp_width
    key = profile.strip().lower()
    if key not in STEERING_PROFILES:
        raise ValueError(
            f"profile must be one of {tuple(STEERING_PROFILES)}, got {profile!r}"
        )
    spec = STEERING_PROFILES[key]
    eff_mode = mode
    if eff_mode is None:
        if rank == 2:
            eff_mode = spec["mode_r2"]
        elif spec["mode_r1"] is not None:
            eff_mode = "linear-add" if default_mode in ("clamp-add", "linear-add") else spec["mode_r1"]
    eff_min_tau = min_tau if min_tau is not None else spec["min_tau"]
    return (
        eff_mode,
        spec["method"],
        float(spec["safety_margin"]),
        float(spec["normal_quantile"]),
        eff_min_tau,
        float(spec["ramp_frac"]),
        float(spec["min_ramp_width"]),
    )


def _fit_tau_f32(
    s_norm_f32: np.ndarray,
    s_trig_f64: np.ndarray,
    method: str,
    safety_margin: float,
    normal_quantile: float,
    min_tau: float | None = None,
) -> tuple[np.float32, bool]:
    """Fit float32 threshold `tau_f32` and apply optional `min_tau` floor."""
    if method == "linear":
        return np.float32(0.0), False

    s_norm = s_norm_f32.astype(np.float64)
    max_norm = float(np.max(s_norm))
    std_norm = float(np.std(s_norm, ddof=1)) if s_norm.size > 1 else 0.0
    p10_trig = float(np.percentile(s_trig_f64, 10))
    mean_trig = float(np.mean(s_trig_f64))

    if method == "zero-fp":
        gap = p10_trig - max_norm
        if gap > 0.0:
            tau_val = max_norm + safety_margin * gap
        else:
            tau_val = max_norm + max(safety_margin, 1e-3) * max(std_norm, 1e-3)
        # Guarantee strict `s_norm <= tau_f32` in IEEE float32 (zero false triggers).
        tau_f32 = np.float32(tau_val)
        max_norm_f32 = np.float32(np.max(s_norm_f32))
        if tau_f32 <= max_norm_f32:
            tau_f32 = np.nextafter(max_norm_f32, np.float32(np.inf))
    else:
        q_val = float(np.percentile(s_norm, normal_quantile))
        if safety_margin > 0.0:
            gap = mean_trig - q_val
            step = safety_margin * gap if gap > 0.0 else safety_margin * max(std_norm, 1e-3)
            tau_f32 = np.float32(q_val + step)
        else:
            tau_f32 = np.float32(q_val)

    clamped = False
    if min_tau is not None:
        min_tau_f32 = np.float32(min_tau)
        if tau_f32 < min_tau_f32:
            tau_f32 = min_tau_f32
            clamped = True
    return tau_f32, clamped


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


def calibrate_joint_r2(
    vec: SteerVector,
    normal_acts: np.ndarray,
    trigger_acts: np.ndarray,
    mode: str | None = None,
    safety_margin: float = 0.25,
    method: str = "zero-fp",
    normal_quantile: float = 99.0,
    min_tau: float | None = None,
    ramp_frac: float = 0.50,
    min_ramp_width: float = 0.15,
    profile: str | None = None,
    min_auroc: float = 0.0,
    min_cohen_d: float = 0.0,
    keep_active: bool = False,
    layer_range: str | None = None,
    alpha: float | None = None,
    bos_acts: np.ndarray | None = None,
) -> tuple[SteerVector, dict]:
    """Calibrate a Rank-2 `.svec v2` vector for `joint-sub` or `linear-sub` mode.

    Supports optional named gradient profiles (`surgical`, `balanced`, `strong`, `linear`)
    spanning strict zero-FP clamping (~99.6% bit-exact) to unconditional 1:1 linear projection.
    """
    if vec.rank != 2 or vec.r2_hat is None:
        raise ValueError("calibrate_joint_r2 requires a rank-2 SteerVector (rank=2)")
    mode, method, safety_margin, normal_quantile, min_tau, ramp_frac, min_ramp_width = (
        resolve_steering_profile(
            profile=profile,
            rank=2,
            default_mode=vec.default_mode,
            mode=mode,
            method=method,
            safety_margin=safety_margin,
            normal_quantile=normal_quantile,
            min_tau=min_tau,
            ramp_frac=ramp_frac,
            min_ramp_width=min_ramp_width,
        )
    )
    if method not in ("zero-fp", "quantile", "linear"):
        raise ValueError(f"method must be 'zero-fp', 'quantile', or 'linear', got {method!r}")
    if safety_margin < 0.0:
        raise ValueError(f"safety_margin must be >= 0, got {safety_margin}")

    norm = _normalize_acts_3d(normal_acts, vec.n_layers, vec.d_model, "normal")
    trig = _normalize_acts_3d(trigger_acts, vec.n_layers, vec.d_model, "trigger")
    allowed = parse_layer_range(layer_range, vec.n_layers)

    out_active = vec.active.copy()
    out_tau1 = vec.tau.copy()
    out_tau2 = vec.tau2.copy() if vec.tau2 is not None else np.zeros(vec.n_layers, dtype=np.float32)
    out_alpha1 = (
        np.full(vec.n_layers, float(alpha), dtype=np.float32)
        if alpha is not None
        else vec.alpha.copy()
    )
    out_alpha2 = (
        np.full(vec.n_layers, float(alpha), dtype=np.float32)
        if alpha is not None
        else (vec.alpha2.copy() if vec.alpha2 is not None else vec.alpha.copy())
    )
    out_r1 = vec.r_hat.copy()
    out_r2 = vec.r2_hat.copy()

    bos_stats: list[dict] | None = None
    if bos_acts is not None:
        out_r1, bos_stats = orthogonalize_against_bos(out_r1, bos_acts, active=out_active)
        out_r2, _ = orthogonalize_against_bos(out_r2, bos_acts, active=out_active)
        for layer in range(vec.n_layers):
            if bool(out_active[layer]):
                out_r1[layer], out_r2[layer] = gram_schmidt_r2_fp64(out_r1[layer], out_r2[layer])

    layer_reports: list[dict] = []
    n_clamped_min_tau = 0

    for layer in range(vec.n_layers):
        if not bool(vec.active[layer]) or layer not in allowed:
            if layer not in allowed:
                out_active[layer] = False
                out_r1[layer] = 0.0
                out_r2[layer] = 0.0
            layer_reports.append(
                {
                    "layer": layer,
                    "active": False,
                    "rotation_deg": 0.0,
                    "tau": float(out_tau1[layer]),
                    "tau1": float(out_tau1[layer]),
                    "tau2": float(out_tau2[layer]),
                    "auroc": None,
                    "cohen_d": None,
                    "normal_fp_rate": 0.0,
                    "trigger_hit_rate": 0.0,
                    "clamped_by_min_tau": False,
                }
            )
            continue

        # Ensure FP64 orthonormal input basis (u1, u2)
        u1_f32, u2_f32 = gram_schmidt_r2_fp64(out_r1[layer], out_r2[layer])
        u1 = u1_f32.astype(np.float64)
        u2 = u2_f32.astype(np.float64)

        # Rotate strictly inside span(u1, u2) so v1 aligns with between-class contrast.
        mu_norm = np.mean(norm[:, layer, :].astype(np.float64), axis=0)
        mu_trig = np.mean(trig[:, layer, :].astype(np.float64), axis=0)
        delta = mu_trig - mu_norm
        c1 = float(np.dot(delta, u1))
        c2 = float(np.dot(delta, u2))
        c_norm = math.hypot(c1, c2)
        if c_norm > 1e-12:
            cos_t = c1 / c_norm
            sin_t = c2 / c_norm
            v1_64 = cos_t * u1 + sin_t * u2
            v2_64 = -sin_t * u1 + cos_t * u2
            rot_deg = math.degrees(math.atan2(sin_t, cos_t))
        else:
            v1_64, v2_64 = u1, u2
            rot_deg = 0.0

        v1, v2 = gram_schmidt_r2_fp64(v1_64, v2_64)
        s1_norm_f32 = norm[:, layer, :] @ v1
        s1_trig_f32 = trig[:, layer, :] @ v1
        s1_norm = s1_norm_f32.astype(np.float64)
        s1_trig = s1_trig_f32.astype(np.float64)

        max_norm = float(np.max(s1_norm))
        p10_trig = float(np.percentile(s1_trig, 10))
        ref_mean = float(np.mean(s1_trig))
        auroc = compute_auroc(s1_trig, s1_norm)
        cohen_d = compute_cohen_d(s1_trig, s1_norm)

        tau1_f32, clamped_min = _fit_tau_f32(
            s_norm_f32=s1_norm_f32,
            s_trig_f64=s1_trig,
            method=method,
            safety_margin=safety_margin,
            normal_quantile=normal_quantile,
            min_tau=min_tau,
        )
        if clamped_min:
            n_clamped_min_tau += 1

        if method == "linear":
            tau2_f32 = np.float32(0.0)
            fp_rate = 1.0
            hit_rate = 1.0
        else:
            w = max(float(ramp_frac) * (ref_mean - float(tau1_f32)), float(min_ramp_width))
            tau2_f32 = np.float32(w)
            fp_rate = float(np.mean(s1_norm_f32 > tau1_f32))
            hit_rate = float(np.mean(s1_trig_f32 > tau1_f32))

        keep = True
        if not keep_active and method != "linear":
            keep = (auroc >= min_auroc) and (cohen_d >= min_cohen_d) and (hit_rate > 0.0)

        out_active[layer] = keep
        out_tau1[layer] = tau1_f32
        out_tau2[layer] = tau2_f32
        if keep:
            out_r1[layer] = v1
            out_r2[layer] = v2
        else:
            out_r1[layer] = 0.0
            out_r2[layer] = 0.0

        layer_reports.append(
            {
                "layer": layer,
                "active": bool(keep),
                "rotation_deg": rot_deg,
                "tau": float(tau1_f32),
                "tau1": float(tau1_f32),
                "tau2": float(tau2_f32),
                "max_normal": max_norm,
                "mean_normal": float(np.mean(s1_norm)),
                "p10_trigger": p10_trig,
                "mean_trigger": ref_mean,
                "auroc": auroc,
                "cohen_d": cohen_d,
                "normal_fp_rate": fp_rate,
                "trigger_hit_rate": hit_rate,
                "clamped_by_min_tau": clamped_min,
            }
        )

    eff_mode = "joint-sub" if mode is None else mode
    calibrated = SteerVector(
        n_layers=vec.n_layers,
        d_model=vec.d_model,
        default_mode=eff_mode,
        active=out_active,
        tau=out_tau1,
        alpha=out_alpha1,
        r_hat=out_r1,
        flags=vec.flags,
        rank=2,
        tau2=out_tau2,
        alpha2=out_alpha2,
        r2_hat=out_r2,
        version=SVEC_VERSION_V2,
    )

    active_rows = [row for row in layer_reports if row["active"]]
    report = {
        "rank": 2,
        "n_normal": int(norm.shape[0]),
        "n_trigger": int(trig.shape[0]),
        "n_layers": vec.n_layers,
        "n_active_before": vec.n_active,
        "n_active_after": calibrated.n_active,
        "n_flipped": 0,
        "n_clamped_min_tau": n_clamped_min_tau,
        "profile": profile,
        "min_tau": min_tau,
        "ramp_frac": ramp_frac,
        "min_ramp_width": min_ramp_width,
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


def calibrate_activations(
    vec: SteerVector,
    normal_acts: np.ndarray,
    trigger_acts: np.ndarray,
    mode: str | None = None,
    safety_margin: float = 0.25,
    method: str = "zero-fp",
    normal_quantile: float = 99.0,
    min_tau: float | None = None,
    profile: str | None = None,
    orient: bool = True,
    min_auroc: float = 0.0,
    min_cohen_d: float = 0.0,
    keep_active: bool = False,
    layer_range: str | None = None,
    alpha: float | None = None,
    bos_acts: np.ndarray | None = None,
) -> tuple[SteerVector, dict]:
    """Fit per-layer `tau_l` (and orient signs / rotate 2D plane) on `(N_tokens, L, D)` arrays.

    Supports both single-token prompt-end arrays `(N_prompts, L, D)` and decode-inclusive
    multi-token arrays `(N_tokens, L, D)` or `(N_prompts, T_tokens, L, D)`.
    Pass `profile` (`surgical`, `balanced`, `strong`, `linear`) to pick along the measured
    4-level steering gradient from strict bit-exact clamping to unconditional 1:1 linear.
    Pass `min_tau=0.0` to forbid negative thresholds that fire on intermediate system/tool tokens.
    For rank-2 vectors (`vec.rank == 2`), delegates to `calibrate_joint_r2`.

    Methods:
      - `zero-fp` (default): sets `tau_l` strictly above `max(s_normal)` so every
        normal calibration token has 0% false trigger rate. When `p10(s_trigger) > max(s_normal)`,
        places `tau_l = max(s_normal) + safety_margin * (p10(s_trigger) - max(s_normal))`.
        Otherwise uses `max(s_normal) + max(safety_margin, 1e-3) * max(std(s_normal), 1e-3)`.
      - `quantile`: sets `tau_l = percentile(s_normal, normal_quantile)` (+ optional gap/std margin).
      - `linear`: sets `tau_l = 0.0` for unconditional linear projection across 100% of tokens.
    """
    if vec.rank == 2:
        return calibrate_joint_r2(
            vec=vec,
            normal_acts=normal_acts,
            trigger_acts=trigger_acts,
            mode=mode,
            safety_margin=safety_margin,
            method=method,
            normal_quantile=normal_quantile,
            min_tau=min_tau,
            profile=profile,
            min_auroc=min_auroc,
            min_cohen_d=min_cohen_d,
            keep_active=keep_active,
            layer_range=layer_range,
            alpha=alpha,
            bos_acts=bos_acts,
        )

    mode, method, safety_margin, normal_quantile, min_tau, _, _ = resolve_steering_profile(
        profile=profile,
        rank=1,
        default_mode=vec.default_mode,
        mode=mode,
        method=method,
        safety_margin=safety_margin,
        normal_quantile=normal_quantile,
        min_tau=min_tau,
    )

    norm = _normalize_acts_3d(normal_acts, vec.n_layers, vec.d_model, "normal")
    trig = _normalize_acts_3d(trigger_acts, vec.n_layers, vec.d_model, "trigger")

    if method not in ("zero-fp", "quantile", "linear"):
        raise ValueError(f"method must be 'zero-fp', 'quantile', or 'linear', got {method!r}")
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
    n_clamped_min_tau = 0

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
                    "clamped_by_min_tau": False,
                }
            )
            continue

        r = out_r[layer].astype(np.float32, copy=True)
        s_norm_f32 = norm[:, layer, :] @ r
        s_trig_f32 = trig[:, layer, :] @ r
        s_norm = s_norm_f32.astype(np.float64)
        s_trig = s_trig_f32.astype(np.float64)

        flipped = False
        if orient and float(np.mean(s_trig)) < float(np.mean(s_norm)):
            r = -r
            s_norm_f32 = norm[:, layer, :] @ r
            s_trig_f32 = trig[:, layer, :] @ r
            s_norm = s_norm_f32.astype(np.float64)
            s_trig = s_trig_f32.astype(np.float64)
            out_r[layer] = r
            flipped = True
            n_flipped += 1

        max_norm = float(np.max(s_norm))
        p10_trig = float(np.percentile(s_trig, 10))
        auroc = compute_auroc(s_trig, s_norm)
        cohen_d = compute_cohen_d(s_trig, s_norm)

        tau_f32, clamped_min = _fit_tau_f32(
            s_norm_f32=s_norm_f32,
            s_trig_f64=s_trig,
            method=method,
            safety_margin=safety_margin,
            normal_quantile=normal_quantile,
            min_tau=min_tau,
        )
        if clamped_min:
            n_clamped_min_tau += 1

        # Evaluate hit rates using the exact float32 dot + threshold comparison used on device.
        if method == "linear":
            fp_rate = 1.0
            hit_rate = 1.0
        else:
            fp_rate = float(np.mean(s_norm_f32 > tau_f32))
            hit_rate = float(np.mean(s_trig_f32 > tau_f32))

        keep = True
        if not keep_active and method != "linear":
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
                "clamped_by_min_tau": clamped_min,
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
        "rank": 1,
        "n_normal": int(norm.shape[0]),
        "n_trigger": int(trig.shape[0]),
        "n_layers": vec.n_layers,
        "n_active_before": vec.n_active,
        "n_active_after": calibrated.n_active,
        "n_flipped": n_flipped,
        "n_clamped_min_tau": n_clamped_min_tau,
        "profile": profile,
        "min_tau": min_tau,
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
    normal_path: str | Path | Sequence[str | Path],
    trigger_path: str | Path | Sequence[str | Path],
    model_path: str | Path | None = None,
    llama_cli: str | Path = "llama-cli",
    mode: str | None = None,
    safety_margin: float = 0.25,
    method: str = "zero-fp",
    normal_quantile: float = 99.0,
    min_tau: float | None = None,
    profile: str | None = None,
    orient: bool = True,
    min_auroc: float = 0.0,
    min_cohen_d: float = 0.0,
    keep_active: bool = False,
    layer_range: str | None = None,
    alpha: float | None = None,
    bos_vec_path: str | Path | None = None,
    save_dumps_dir: str | Path | None = None,
    include_decode: bool = False,
    decode_tokens: int = 1,
    extra_args: Sequence[str] | None = None,
) -> tuple[SteerVector, dict]:
    """Load an `.svec` (v1 or v2), calibrate thresholds from normal/trigger dumps or prompts, and save."""
    vec = load_svec(in_path)

    def _load_one(p: Path, label: str, inc_decode: bool) -> np.ndarray:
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
            n_predict=max(1, int(decode_tokens)) if inc_decode else 1,
            include_decode=inc_decode,
            extra_args=extra_args,
        )

    def _load_many(spec: str | Path | Sequence[str | Path], label: str, inc_decode: bool) -> np.ndarray:
        if isinstance(spec, (str, Path)):
            return _load_one(Path(spec), label, inc_decode)
        chunks = [
            _load_one(Path(item), f"{label}_{idx}", inc_decode)
            for idx, item in enumerate(spec)
        ]
        return np.concatenate(chunks, axis=0)

    norm_acts = _load_many(normal_path, "normal", include_decode)
    trig_acts = _load_many(trigger_path, "trigger", False)
    bos_acts = load_sdump(bos_vec_path) if bos_vec_path is not None else None
    calibrated, report = calibrate_activations(
        vec=vec,
        normal_acts=norm_acts,
        trigger_acts=trig_acts,
        mode=mode,
        safety_margin=safety_margin,
        method=method,
        normal_quantile=normal_quantile,
        min_tau=min_tau,
        profile=profile,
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
