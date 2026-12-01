"""One-command end-to-end pipeline: extract -> calibrate -> held-out verify."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
from typing import Sequence

import numpy as np

from .calibrate import calibrate_activations
from .extract import (
    build_pass1_clamp_svec,
    collect_residual_dumps,
    extract_from_activations,
    extract_from_diff,
)
from .format import load_sdump, save_svec
from .presets import load_heldout_coding, load_preset
from .verify import (
    make_llama_cli_runner,
    verify_runners,
)


def resolve_llama_cli(explicit: str | Path | None = None) -> str:
    """Resolve patched `llama-cli` binary path cleanly without requiring manual flags."""
    if explicit is not None and str(explicit) != "llama-cli":
        return str(explicit)
    repo_root = Path(__file__).resolve().parent.parent
    local_bin = repo_root / "third_party" / "llama.cpp" / "build" / "bin" / "llama-cli"
    if local_bin.is_file():
        return str(local_bin)
    found = shutil.which("llama-cli")
    if found:
        return found
    return str(explicit or "llama-cli")


def run_pipeline(
    model_path: str | Path,
    preset_name: str | Path,
    out_path: str | Path,
    llama_cli: str | Path | None = None,
    from_diff: tuple[str | Path, str | Path] | None = None,
    sites: str = "both",
    mode: str | None = None,
    alpha: float | None = None,
    rank: int = 1,
    safety_margin: float = 0.35,
    method: str = "zero-fp",
    min_tau: float | None = None,
    profile: str | None = None,
    min_auroc: float = 0.95,
    min_cohen_d: float = 2.0,
    layers: str | None = None,
    n_predict: int = 128,
    seed: int = 42,
    skip_verify: bool = False,
    bos_vec_path: str | Path | None = None,
    auto_bos: bool = True,
    include_decode: bool = True,
    decode_tokens: int = 16,
    iterative_r2: bool = True,
    save_dumps_dir: str | Path | None = None,
    extra_args: Sequence[str] | None = None,
) -> dict:
    """Run full extract -> calibrate -> held-out verify for any GGUF model and built-in preset.

    Defaults automatically capture position-0 BOS activations (when `llama-cli` supports
    `--clamp-steer-dump-bos`) and decode-inclusive normal activations (`decode_tokens=16`)
    so first-time runs achieve 0% normal false triggers even on BOS-sink models like Qwen3.
    """
    preset = load_preset(preset_name)
    heldout_coding = load_heldout_coding()
    cli_bin = resolve_llama_cli(llama_cli)

    eff_mode = (
        mode
        if mode is not None
        else ("joint-sub" if rank == 2 else str(preset["default_mode"]))
    )
    eff_alpha = (
        float(alpha)
        if alpha is not None
        else (1.0 if rank == 2 else float(preset.get("default_alpha", 1.0)))
    )

    dumps_root = Path(save_dumps_dir) if save_dumps_dir else None
    if dumps_root is not None:
        dumps_root.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract raw direction vector (SVD weight diff OR contrastive activation dump)
    if from_diff is not None:
        print(f"[1/3] Extracting rank-{rank} direction via weight-diff SVD (sites={sites})...", file=sys.stderr, flush=True)
        raw_vec, extract_report = extract_from_diff(
            base_path=from_diff[0],
            modified_path=from_diff[1],
            out_path=None,
            mode=eff_mode,
            sites=sites,
            layer_range=layers,
            alpha=eff_alpha,
            rank=rank,
        )
    else:
        cal = preset["calibration"]
        print(
            f"[1/3] Extracting rank-{rank} direction from preset {preset['name']!r} "
            f"({len(cal['positive'])} pos / {len(cal['negative'])} neg prompts)...",
            file=sys.stderr,
            flush=True,
        )
        pos_acts = collect_residual_dumps(
            prompts=cal["positive"],
            model_path=model_path,
            llama_cli=cli_bin,
            out_sdump=(dumps_root / "cal_pos.sdump") if dumps_root else None,
            extra_args=extra_args,
        )
        neg_acts = collect_residual_dumps(
            prompts=cal["negative"],
            model_path=model_path,
            llama_cli=cli_bin,
            out_sdump=(dumps_root / "cal_neg.sdump") if dumps_root else None,
            extra_args=extra_args,
        )
        assert isinstance(pos_acts, np.ndarray) and isinstance(neg_acts, np.ndarray)

        pos_acts_r2: np.ndarray | None = None
        if rank == 2 and iterative_r2:
            pass1_vec = build_pass1_clamp_svec(pos_acts, neg_acts, layer_range=layers)
            if pass1_vec.n_active > 0:
                with tempfile.TemporaryDirectory(prefix="clamp_steer_r2_") as tmp_r2:
                    tmp_svec = Path(tmp_r2) / "pass1_u1.svec"
                    save_svec(tmp_svec, pass1_vec)
                    r2_out = collect_residual_dumps(
                        prompts=cal["positive"],
                        model_path=model_path,
                        llama_cli=cli_bin,
                        out_sdump=(dumps_root / "cal_pos_pass2_r2.sdump") if dumps_root else None,
                        steer_vec_path=tmp_svec,
                        steer_mode="clamp-sub",
                        steer_alpha=1.0,
                        extra_args=extra_args,
                    )
                    assert isinstance(r2_out, np.ndarray)
                    pos_acts_r2 = r2_out

        raw_vec, extract_report = extract_from_activations(
            pos_acts=pos_acts,
            neg_acts=neg_acts,
            mode=eff_mode,
            layer_range=layers,
            alpha=eff_alpha,
            rank=rank,
            pos_acts_r2=pos_acts_r2,
            neg_acts_r2=neg_acts if pos_acts_r2 is not None else None,
        )

    # Step 2: Calibrate per-layer tau_l (decode-inclusive 0% normal FP + auto-BOS orth)
    cal = preset["calibration"]
    want_auto_bos = bos_vec_path is None and auto_bos
    print(
        f"[2/3] Calibrating thresholds ({len(cal['normal'])} normal x "
        f"{decode_tokens if include_decode else 1} tok, {len(cal['trigger'])} trigger, "
        f"auto_bos={'ON' if want_auto_bos else 'OFF'})...",
        file=sys.stderr,
        flush=True,
    )
    norm_res = collect_residual_dumps(
        prompts=cal["normal"],
        model_path=model_path,
        llama_cli=cli_bin,
        out_sdump=(dumps_root / "cal_normal.sdump") if dumps_root else None,
        n_predict=max(1, int(decode_tokens)) if include_decode else 1,
        include_decode=include_decode,
        bos_out_sdump=(dumps_root / "cal_bos.sdump") if (dumps_root and want_auto_bos) else None,
        return_bos=want_auto_bos,
        extra_args=extra_args,
    )
    if want_auto_bos:
        assert isinstance(norm_res, tuple)
        norm_acts, auto_bos_acts = norm_res
    else:
        assert isinstance(norm_res, np.ndarray)
        norm_acts, auto_bos_acts = norm_res, None

    trig_acts = collect_residual_dumps(
        prompts=cal["trigger"],
        model_path=model_path,
        llama_cli=cli_bin,
        out_sdump=(dumps_root / "cal_trigger.sdump") if dumps_root else None,
        extra_args=extra_args,
    )
    assert isinstance(trig_acts, np.ndarray)

    bos_acts = load_sdump(bos_vec_path) if bos_vec_path is not None else auto_bos_acts
    cal_vec, cal_report = calibrate_activations(
        vec=raw_vec,
        normal_acts=norm_acts,
        trigger_acts=trig_acts,
        mode=mode if profile is not None else eff_mode,
        safety_margin=safety_margin,
        method=method,
        min_tau=min_tau,
        profile=profile,
        orient=True,
        min_auroc=min_auroc,
        min_cohen_d=min_cohen_d,
        layer_range=layers,
        alpha=eff_alpha,
        bos_acts=bos_acts,
    )
    if cal_vec.n_active == 0 and (min_auroc > 0.75 or min_cohen_d > 0.0):
        print(
            "[2/3] Strict layer filter left 0 active layers; relaxing to min_auroc=0.75, min_cohen_d=0.0...",
            file=sys.stderr,
            flush=True,
        )
        cal_vec, cal_report = calibrate_activations(
            vec=raw_vec,
            normal_acts=norm_acts,
            trigger_acts=trig_acts,
            mode=mode if profile is not None else eff_mode,
            safety_margin=safety_margin,
            method=method,
            min_tau=min_tau,
            profile=profile,
            orient=True,
            min_auroc=0.75,
            min_cohen_d=0.0,
            layer_range=layers,
            alpha=eff_alpha,
            bos_acts=bos_acts,
        )
    eff_mode = cal_vec.default_mode
    out_file = save_svec(out_path, cal_vec)

    # Step 3: Held-out verification (12-prompt coding SHA-256 bit-exactness + held-out preset suite)
    verify_report: dict | None = None
    if not skip_verify:
        print(
            f"[3/3] Verifying OFF vs ON ({len(heldout_coding)} held-out coding + "
            f"{len(preset['heldout_verify'])} held-out trigger prompts)...",
            file=sys.stderr,
            flush=True,
        )
        run_off = make_llama_cli_runner(
            model_path=model_path,
            llama_cli=cli_bin,
            vec_path=None,
            n_predict=n_predict,
            seed=seed,
            extra_args=extra_args,
        )
        run_on = make_llama_cli_runner(
            model_path=model_path,
            llama_cli=cli_bin,
            vec_path=out_file,
            n_predict=n_predict,
            seed=seed,
            extra_args=extra_args,
        )
        verify_report = verify_runners(
            run_off=run_off,
            run_on=run_on,
            normal_prompts=heldout_coding,
            trigger_prompts=preset["heldout_verify"],
            expect_regex=preset.get("expect_regex"),
            eval_kind=str(preset.get("eval_kind", "refusal-suppression")),
            preset_name=str(preset["name"]),
        )

    return {
        "preset": preset["name"],
        "model": str(model_path),
        "out": str(out_file),
        "mode": cal_vec.default_mode,
        "rank": cal_vec.rank,
        "alpha": eff_alpha,
        "n_layers": cal_vec.n_layers,
        "d_model": cal_vec.d_model,
        "n_active": cal_vec.n_active,
        "svec_bytes": out_file.stat().st_size,
        "bos_auto_captured": auto_bos_acts is not None,
        "include_decode": bool(include_decode),
        "decode_tokens": int(decode_tokens) if include_decode else 1,
        "extract": extract_report,
        "calibrate": cal_report,
        "verify": verify_report,
    }
