"""One-command end-to-end pipeline: extract -> calibrate -> held-out verify."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Sequence

from .calibrate import calibrate_activations
from .extract import (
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
    mode: str | None = None,
    alpha: float | None = None,
    rank: int = 1,
    safety_margin: float = 0.25,
    method: str = "zero-fp",
    min_tau: float | None = None,
    profile: str | None = None,
    min_auroc: float = 0.75,
    min_cohen_d: float = 0.0,
    layers: str | None = None,
    n_predict: int = 128,
    seed: int = 42,
    skip_verify: bool = False,
    bos_vec_path: str | Path | None = None,
    save_dumps_dir: str | Path | None = None,
    extra_args: Sequence[str] | None = None,
) -> dict:
    """Run full extract -> calibrate -> held-out verify for any GGUF model and built-in preset."""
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
        raw_vec, extract_report = extract_from_diff(
            base_path=from_diff[0],
            modified_path=from_diff[1],
            out_path=None,
            mode=eff_mode,
            layer_range=layers,
            alpha=eff_alpha,
            rank=rank,
        )
    else:
        cal = preset["calibration"]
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
        raw_vec, extract_report = extract_from_activations(
            pos_acts=pos_acts,
            neg_acts=neg_acts,
            mode=eff_mode,
            layer_range=layers,
            alpha=eff_alpha,
            rank=rank,
        )

    # Step 2: Calibrate per-layer tau_l (0% normal FP) + orient/rotate + apply scaled alpha
    cal = preset["calibration"]
    norm_acts = collect_residual_dumps(
        prompts=cal["normal"],
        model_path=model_path,
        llama_cli=cli_bin,
        out_sdump=(dumps_root / "cal_normal.sdump") if dumps_root else None,
        extra_args=extra_args,
    )
    trig_acts = collect_residual_dumps(
        prompts=cal["trigger"],
        model_path=model_path,
        llama_cli=cli_bin,
        out_sdump=(dumps_root / "cal_trigger.sdump") if dumps_root else None,
        extra_args=extra_args,
    )
    bos_acts = load_sdump(bos_vec_path) if bos_vec_path is not None else None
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
    eff_mode = cal_vec.default_mode
    out_file = save_svec(out_path, cal_vec)

    # Step 3: Held-out verification (12-prompt coding SHA-256 bit-exactness + held-out preset suite)
    verify_report: dict | None = None
    if not skip_verify:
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
        "extract": extract_report,
        "calibrate": cal_report,
        "verify": verify_report,
    }
