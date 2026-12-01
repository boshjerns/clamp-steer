"""Command-line interface for `clamp-steer`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .calibrate import STEERING_PROFILES, calibrate_svec
from .extract import extract_from_diff, extract_from_prompts
from .format import MODE_TO_ID, format_inspect_table, inspect_svec, merge_svec, save_svec
from .pipeline import resolve_llama_cli, run_pipeline
from .presets import list_presets
from .verify import format_verify_report, verify_files


def _fmt_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GiB"
    if n >= 1024**2:
        return f"{n / (1024**2):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _format_transfer_line(label: str, stats: dict | None) -> str | None:
    if not stats or not stats.get("is_remote"):
        return None
    fetched = int(stats.get("bytes_fetched") or 0)
    total = stats.get("total_checkpoint_bytes")
    reqs = int(stats.get("http_requests") or 0)
    if total:
        pct = 100.0 * fetched / total
        return (
            f"Streamed {label}: {_fmt_bytes(fetched)} / {_fmt_bytes(int(total))} "
            f"({pct:.1f}%, {reqs} Range requests, 0 bytes saved to disk)"
        )
    return f"Streamed {label}: {_fmt_bytes(fetched)} ({reqs} Range requests, 0 bytes saved to disk)"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clamp-steer",
        description="Conditional clamped activation steering and matrix-free SVD toolkit for llama.cpp",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- run / auto (1-command end-to-end) ---
    p_run = sub.add_parser(
        "run",
        aliases=["auto"],
        help="One-command extract -> calibrate -> held-out verify using built-in model-agnostic presets",
    )
    p_run.add_argument("-m", "--model", required=True, help="Target GGUF model path")
    p_run.add_argument(
        "--preset",
        required=True,
        help="Built-in preset name (false-refusal, systems-kernel, doctor, electrician, concise-engineer) or .json path",
    )
    p_run.add_argument("-o", "--out", required=True, help="Output calibrated `.svec` path")
    p_run.add_argument(
        "--from-diff",
        nargs=2,
        metavar=("BASE", "MODIFIED"),
        default=None,
        help="Optional local or remote (hf://... / https://...) base/modified checkpoints for zero-inference SVD extraction",
    )
    p_run.add_argument(
        "--sites",
        choices=("both", "attn", "ffn"),
        default="both",
        help="Residual-writing projection sites for --from-diff (default: both)",
    )
    p_run.add_argument("--llama-cli", default=None, help="Path to patched llama-cli binary (auto-detected if omitted)")
    p_run.add_argument("--mode", choices=sorted(MODE_TO_ID), default=None, help="Override preset default_mode")
    p_run.add_argument("--rank", type=int, choices=(1, 2), default=1, help="Subspace rank: 1 (.svec v1) or 2 (.svec v2)")
    p_run.add_argument("--alpha", type=float, default=None, help="Per-layer strength multiplier (default: preset default_alpha)")
    p_run.add_argument("--safety-margin", type=float, default=0.25, help="Zero-FP calibration margin above max normal score")
    p_run.add_argument("--method", choices=("zero-fp", "quantile", "linear"), default="zero-fp", help="Threshold fitting method")
    p_run.add_argument(
        "--profile",
        choices=tuple(STEERING_PROFILES),
        default=None,
        help="Named 4-step steering gradient: surgical (~99.6%% pure), balanced (~98%% pure), strong (~88%% pure, fast ramp), linear (100%% 1:1)",
    )
    p_run.add_argument(
        "--min-tau",
        type=float,
        default=None,
        help="Minimum allowed threshold tau (e.g. 0.0 to forbid negative thresholds on intermediate system/tool tokens)",
    )
    p_run.add_argument("--min-auroc", type=float, default=0.75, help="Deactivate layers below this calibration AUROC")
    p_run.add_argument("--min-cohen-d", type=float, default=0.0, help="Deactivate layers below this Cohen's d")
    p_run.add_argument("--layers", default=None, help="Restrict active layers, e.g. 12:40")
    p_run.add_argument("-n", "--n-predict", type=int, default=128, help="Max generated tokens per verification prompt")
    p_run.add_argument("--seed", type=int, default=42, help="Greedy decoding seed")
    p_run.add_argument("--skip-verify", action="store_true", help="Skip held-out OFF vs ON verification step")
    p_run.add_argument(
        "--bos-vec",
        default=None,
        help="Optional pre-dumped BOS activation (.sdump/.npy); otherwise auto-captured via --clamp-steer-dump-bos",
    )
    p_run.add_argument(
        "--no-auto-bos",
        action="store_true",
        help="Disable automatic position-0 BOS sink orthogonalization",
    )
    p_run.add_argument(
        "--no-include-decode",
        action="store_true",
        help="Disable decode-inclusive normal calibration (use prompt-end tokens only)",
    )
    p_run.add_argument(
        "--decode-tokens",
        type=int,
        default=16,
        help="Decode tokens per normal calibration prompt when decode-inclusive calibration is enabled (default: 16)",
    )
    p_run.add_argument(
        "--no-iterative-r2",
        action="store_true",
        help="Disable Pass-2 clamped residual extraction when --rank 2 runs from prompts",
    )
    p_run.add_argument("--save-dumps-dir", default=None, help="Optional dir to keep raw calibration .sdump files")
    p_run.add_argument("--json-out", default=None, help="Write full pipeline JSON report to path")
    p_run.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to llama-cli")

    # --- presets ---
    p_pre = sub.add_parser("presets", help="List built-in calibration and held-out verification presets")
    p_pre.add_argument("--json", dest="as_json", action="store_true", help="Print JSON")

    # --- extract ---
    p_ext = sub.add_parser(
        "extract",
        help="Extract a `.svec` steering vector from prompts or a base/modified weight diff (local or hf:// Range-streamed)",
    )
    src = p_ext.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--from-prompts",
        nargs=2,
        metavar=("POSITIVE", "NEGATIVE"),
        help="Extract from positive/negative prompt files (.txt/.jsonl) or pre-dumped (.sdump/.npy)",
    )
    src.add_argument(
        "--from-diff",
        nargs=2,
        metavar=("BASE", "MODIFIED"),
        help="Zero-inference matrix-free rank-1 or rank-2 SVD from local or remote (hf://... / https://...) GGUF/Safetensors",
    )
    p_ext.add_argument("-o", "--out", required=True, help="Output `.svec` path")
    p_ext.add_argument(
        "-m",
        "--model",
        default=None,
        help="GGUF model path (required when --from-prompts receives .txt/.jsonl files)",
    )
    p_ext.add_argument("--llama-cli", default="llama-cli", help="Path to patched llama-cli binary")
    p_ext.add_argument(
        "--mode",
        choices=sorted(MODE_TO_ID),
        default=None,
        help="Default steering mode in header (default: clamp-add for prompts, clamp-sub for rank-1 diff, joint-sub for rank-2)",
    )
    p_ext.add_argument(
        "--rank",
        type=int,
        choices=(1, 2),
        default=1,
        help="Subspace rank: 1 (.svec v1) or 2 (.svec v2 with FP64 Gram-Schmidt orthonormalization)",
    )
    p_ext.add_argument(
        "--sites",
        choices=("both", "attn", "ffn"),
        default="both",
        help="Residual-writing projection sites for --from-diff (default: both)",
    )
    p_ext.add_argument(
        "--no-iterative-r2",
        action="store_true",
        help="Disable Pass-2 clamped residual extraction when --rank 2 runs from prompts",
    )
    p_ext.add_argument("--layers", default=None, help="Active layer subset, e.g. 12:40 or 8-32")
    p_ext.add_argument("--alpha", type=float, default=1.0, help="Initial per-layer alpha (default: 1.0)")
    p_ext.add_argument("--min-cohen-d", type=float, default=0.0, help="Min Cohen's d (from-prompts)")
    p_ext.add_argument("--min-auroc", type=float, default=0.0, help="Min AUROC (from-prompts)")
    p_ext.add_argument("--save-dumps-dir", default=None, help="Optional dir to save raw .sdump files")
    p_ext.add_argument(
        "--tensor-pattern",
        default=None,
        help="Custom regex with (?P<layer>\\d+) group for --from-diff tensor matching",
    )
    p_ext.add_argument("--min-diff-norm", type=float, default=1e-5, help="Min sigma_1 to mark layer active")
    p_ext.add_argument("--min-rank1-energy", type=float, default=0.0, help="Min rank energy ratio (rank-1 or cum rank-2)")
    p_ext.add_argument("--svd-iters", type=int, default=24, help="Max power/subspace iteration steps per layer")
    p_ext.add_argument("--no-align-signs", action="store_true", help="Disable adjacent-layer sign smoothing")
    p_ext.add_argument("--json-out", default=None, help="Write extraction report JSON to path")
    p_ext.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to llama-cli")

    # --- calibrate ---
    p_cal = sub.add_parser(
        "calibrate",
        help="Fit per-layer tau_l thresholds (and orient signs / rotate rank-2 plane) from normal vs trigger prompts/dumps",
    )
    p_cal.add_argument("--in", dest="in_path", required=True, help="Input `.svec` file (v1 or v2)")
    p_cal.add_argument("-o", "--out", required=True, help="Output calibrated `.svec` file")
    p_cal.add_argument(
        "--normal",
        nargs="+",
        required=True,
        help="Normal prompts (.txt/.jsonl) or one or more dump files/dirs (.sdump/.npy, including decode tokens)",
    )
    p_cal.add_argument(
        "--trigger",
        nargs="+",
        required=True,
        help="Trigger prompts (.txt/.jsonl) or one or more dump files/dirs (.sdump/.npy)",
    )
    p_cal.add_argument("-m", "--model", default=None, help="GGUF model path (for .txt/.jsonl inputs)")
    p_cal.add_argument("--llama-cli", default="llama-cli", help="Path to patched llama-cli binary")
    p_cal.add_argument("--mode", choices=sorted(MODE_TO_ID), default=None, help="Override default_mode")
    p_cal.add_argument("--alpha", type=float, default=None, help="Set per-layer alpha multiplier (e.g. 1.5)")
    p_cal.add_argument(
        "--method",
        choices=("zero-fp", "quantile", "linear"),
        default="zero-fp",
        help="Threshold fitting method (default: zero-fp for 0%% false triggers on normal set)",
    )
    p_cal.add_argument(
        "--profile",
        choices=tuple(STEERING_PROFILES),
        default=None,
        help="Named 4-step steering gradient: surgical (~99.6%% pure), balanced (~98%% pure), strong (~88%% pure, fast ramp), linear (100%% 1:1)",
    )
    p_cal.add_argument("--safety-margin", type=float, default=0.25, help="Margin above max normal score")
    p_cal.add_argument("--normal-quantile", type=float, default=99.0, help="Percentile for quantile method")
    p_cal.add_argument(
        "--min-tau",
        type=float,
        default=None,
        help="Minimum allowed threshold tau (e.g. 0.0 to forbid negative thresholds on intermediate system/tool tokens)",
    )
    p_cal.add_argument(
        "--include-decode",
        action="store_true",
        help="When dumping normal prompts with llama-cli, retain all generated decode tokens alongside prompt-end",
    )
    p_cal.add_argument(
        "--decode-tokens",
        type=int,
        default=32,
        help="Number of decode tokens per normal prompt when --include-decode is set (default: 32)",
    )
    p_cal.add_argument("--no-orient", action="store_true", help="Do not flip r_hat[l] sign automatically (rank-1)")
    p_cal.add_argument("--min-auroc", type=float, default=0.0, help="Deactivate layers below this AUROC")
    p_cal.add_argument("--min-cohen-d", type=float, default=0.0, help="Deactivate layers below this Cohen's d")
    p_cal.add_argument("--keep-active", action="store_true", help="Preserve input active mask unchanged")
    p_cal.add_argument("--layers", default=None, help="Restrict active layers to subset, e.g. 12:40")
    p_cal.add_argument(
        "--bos-vec",
        default=None,
        help="Optional BOS activation dump (.sdump/.npy) to orthogonalize r_hat against position-0 attention sinks",
    )
    p_cal.add_argument("--save-dumps-dir", default=None, help="Optional dir to save calibration .sdump files")
    p_cal.add_argument("--json-out", default=None, help="Write calibration report JSON to path")
    p_cal.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to llama-cli")

    # --- inspect ---
    p_ins = sub.add_parser("inspect", help="Inspect header, layer mask, tau/alpha stats, and unit norms")
    p_ins.add_argument("path", help="Path to `.svec` file")
    p_ins.add_argument("--layers", action="store_true", help="Print per-layer table")
    p_ins.add_argument("--json", dest="as_json", action="store_true", help="Print JSON instead of table")

    # --- merge ---
    p_mrg = sub.add_parser("merge", help="Combine multiple rank-1 `.svec` files by weighted per-layer sum")
    p_mrg.add_argument("inputs", nargs="+", help="Input `.svec` files")
    p_mrg.add_argument("-o", "--out", required=True, help="Output merged `.svec` file")
    p_mrg.add_argument("--weights", nargs="+", type=float, default=None, help="Per-input weights")
    p_mrg.add_argument("--mode", choices=sorted(MODE_TO_ID), default=None, help="Output default_mode")
    p_mrg.add_argument(
        "--active-policy",
        choices=("union", "intersection"),
        default="union",
        help="Layer activation merge policy",
    )

    # --- verify ---
    p_ver = sub.add_parser(
        "verify",
        help="Audit any `.svec` OFF vs ON: held-out coding SHA-256 bit-exactness, preset delta, tok/s overhead",
    )
    p_ver.add_argument("--svec", "--vec", dest="vec", default=None, help="Path to `.svec` file (required in llama-cli mode)")
    p_ver.add_argument(
        "--preset",
        default=None,
        help="Built-in preset name (auto-loads heldout_coding.json + preset heldout_verify) or .json path",
    )
    p_ver.add_argument("--normal", default=None, help="Held-out normal prompts file (.txt/.jsonl; overrides heldout_coding.json)")
    p_ver.add_argument("--trigger", default=None, help="Held-out trigger prompts file (.txt/.jsonl; overrides preset heldout_verify)")
    p_ver.add_argument("-m", "--model", default=None, help="GGUF model path (for llama-cli mode)")
    p_ver.add_argument("--llama-cli", default=None, help="Path to patched llama-cli binary (auto-detected if omitted)")
    p_ver.add_argument("--server-off", default=None, help="Baseline llama-server URL (OFF)")
    p_ver.add_argument("--server-on", default=None, help="Steered llama-server URL (ON)")
    p_ver.add_argument("--alpha", type=float, default=None, help="Override --clamp-steer-alpha")
    p_ver.add_argument("--mode", choices=sorted(MODE_TO_ID), default=None, help="Override --clamp-steer-mode")
    p_ver.add_argument("-n", "--n-predict", type=int, default=128, help="Max generated tokens per prompt")
    p_ver.add_argument("--seed", type=int, default=42, help="Greedy decoding seed")
    p_ver.add_argument("--expect-regex", default=None, help="Optional regex scored on trigger outputs")
    p_ver.add_argument("--json-out", default=None, help="Write full verification JSON to path")
    p_ver.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to llama-cli")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in ("run", "auto"):
        res = run_pipeline(
            model_path=args.model,
            preset_name=args.preset,
            out_path=args.out,
            llama_cli=args.llama_cli,
            from_diff=tuple(args.from_diff) if args.from_diff else None,
            sites=args.sites,
            mode=args.mode,
            alpha=args.alpha,
            rank=args.rank,
            safety_margin=args.safety_margin,
            method=args.method,
            min_tau=args.min_tau,
            profile=args.profile,
            min_auroc=args.min_auroc,
            min_cohen_d=args.min_cohen_d,
            layers=args.layers,
            n_predict=args.n_predict,
            seed=args.seed,
            skip_verify=args.skip_verify,
            bos_vec_path=args.bos_vec,
            auto_bos=not args.no_auto_bos,
            include_decode=not args.no_include_decode,
            decode_tokens=args.decode_tokens,
            iterative_r2=not args.no_iterative_r2,
            save_dumps_dir=args.save_dumps_dir,
            extra_args=args.extra_arg,
        )
        cal = res["calibrate"]
        bos_tag = "ON" if cal.get("bos_orthogonalized") else "OFF"
        print(
            f"Built {res['out']} ({res['svec_bytes'] / 1024.0:.1f} KiB): "
            f"preset={res['preset']}, rank={res['rank']}, mode={res['mode']}, alpha={res['alpha']:.2f}, "
            f"active={res['n_active']}/{res['n_layers']}, bos_orth={bos_tag}, "
            f"cal_normal_fp={cal['max_normal_fp_rate'] * 100.0:.2f}%, "
            f"cal_trigger_hit={cal['mean_trigger_hit_rate'] * 100.0:.1f}%"
        )
        if res["verify"] is not None:
            print("")
            print(format_verify_report(res["verify"]))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        if res["verify"] is not None and not res["verify"]["scorecard"]["overall_pass"]:
            return 1
        return 0 if res["n_active"] > 0 else 1

    if args.command == "presets":
        items = list_presets()
        if args.as_json:
            print(json.dumps(items, indent=2))
        else:
            print(f"{'Preset':<18}  {'Mode':<10}  {'Alpha':>5}  {'Cal (P/N/No/Tr)':<16}  {'Heldout':>7}")
            print(f"{'-' * 18}  {'-' * 10}  {'-' * 5}  {'-' * 16}  {'-' * 7}")
            for row in items:
                cal_s = f"{row['n_cal_pos']}/{row['n_cal_neg']}/{row['n_cal_norm']}/{row['n_cal_trig']}"
                print(
                    f"{row['name']:<18}  {row['default_mode']:<10}  "
                    f"{row['default_alpha']:>5.1f}  {cal_s:<16}  {row['n_heldout']:>7}"
                )
        return 0

    if args.command == "extract":
        if args.from_prompts is not None:
            mode = args.mode or ("joint-sub" if args.rank == 2 else "clamp-add")
            vec, report = extract_from_prompts(
                positive_path=args.from_prompts[0],
                negative_path=args.from_prompts[1],
                out_path=args.out,
                model_path=args.model,
                llama_cli=resolve_llama_cli(args.llama_cli),
                mode=mode,
                layer_range=args.layers,
                min_cohen_d=args.min_cohen_d,
                min_auroc=args.min_auroc,
                alpha=args.alpha,
                rank=args.rank,
                iterative_r2=not args.no_iterative_r2,
                save_dumps_dir=args.save_dumps_dir,
                extra_args=args.extra_arg,
            )
            u2_suffix = f", u2={report['u2_method']}" if vec.rank == 2 else ""
            print(
                f"Extracted {args.out}: L={vec.n_layers}, D={vec.d_model}, rank={vec.rank}{u2_suffix}, "
                f"active={vec.n_active}/{vec.n_layers}, mode={vec.default_mode} "
                f"(from {report['n_pos']} pos / {report['n_neg']} neg)"
            )
        else:
            mode = args.mode or ("joint-sub" if args.rank == 2 else "clamp-sub")
            vec, report = extract_from_diff(
                base_path=args.from_diff[0],
                modified_path=args.from_diff[1],
                out_path=args.out,
                mode=mode,
                tensor_pattern=args.tensor_pattern,
                sites=args.sites,
                min_diff_norm=args.min_diff_norm,
                min_rank1_energy=args.min_rank1_energy,
                layer_range=args.layers,
                alpha=args.alpha,
                rank=args.rank,
                n_iters=args.svd_iters,
                align_adjacent_signs=not args.no_align_signs,
            )
            if args.rank == 2:
                active_energies = [
                    row["cum_rank2_energy"] for row in report["layers"] if row["active"]
                ]
                med_e = sum(active_energies) / len(active_energies) if active_energies else 0.0
                print(
                    f"Extracted {args.out}: L={vec.n_layers}, D={vec.d_model}, rank=2, sites={args.sites}, "
                    f"active={vec.n_active}/{vec.n_layers}, mode={vec.default_mode}, "
                    f"mean_cum_rank2_energy={med_e:.4f}"
                )
            else:
                active_energies = [
                    row["rank1_energy"] for row in report["layers"] if row["active"]
                ]
                med_e = sum(active_energies) / len(active_energies) if active_energies else 0.0
                print(
                    f"Extracted {args.out}: L={vec.n_layers}, D={vec.d_model}, rank=1, sites={args.sites}, "
                    f"active={vec.n_active}/{vec.n_layers}, mode={vec.default_mode}, "
                    f"mean_rank1_energy={med_e:.4f}"
                )
            for label, key in (("base", "base_transfer"), ("modified", "modified_transfer")):
                line = _format_transfer_line(label, report.get(key))
                if line:
                    print(line)
            print(f"Note: {report['sign_note']}")

        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    if args.command == "calibrate":
        normal_spec = args.normal[0] if len(args.normal) == 1 else args.normal
        trigger_spec = args.trigger[0] if len(args.trigger) == 1 else args.trigger
        vec, report = calibrate_svec(
            in_path=args.in_path,
            out_path=args.out,
            normal_path=normal_spec,
            trigger_path=trigger_spec,
            model_path=args.model,
            llama_cli=resolve_llama_cli(args.llama_cli),
            mode=args.mode,
            safety_margin=args.safety_margin,
            method=args.method,
            normal_quantile=args.normal_quantile,
            min_tau=args.min_tau,
            profile=args.profile,
            orient=not args.no_orient,
            min_auroc=args.min_auroc,
            min_cohen_d=args.min_cohen_d,
            keep_active=args.keep_active,
            layer_range=args.layers,
            alpha=args.alpha,
            bos_vec_path=args.bos_vec,
            save_dumps_dir=args.save_dumps_dir,
            include_decode=args.include_decode,
            decode_tokens=args.decode_tokens,
            extra_args=args.extra_arg,
        )
        print(
            f"Calibrated {args.out}: rank={vec.rank}, active={vec.n_active}/{vec.n_layers}, "
            f"mode={vec.default_mode}, flipped={report['n_flipped']}, "
            f"max_normal_fp={report['max_normal_fp_rate'] * 100.0:.2f}%, "
            f"mean_trigger_hit={report['mean_trigger_hit_rate'] * 100.0:.1f}%, "
            f"mean_auroc={report['mean_auroc']:.3f}"
        )
        if vec.n_active == 0:
            print(
                "warning: 0 active layers survived calibration (output .svec is a no-op). "
                "Check BOS sink orthogonalization (--bos-vec) or relax --min-auroc / --safety-margin.",
                file=sys.stderr,
            )
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0 if vec.n_active > 0 else 1

    if args.command == "inspect":
        info = inspect_svec(args.path)
        if args.as_json:
            print(json.dumps(info, indent=2))
        else:
            print(format_inspect_table(info, show_layers=args.layers))
        return 0

    if args.command == "merge":
        merged = merge_svec(
            vectors=args.inputs,
            weights=args.weights,
            mode=args.mode,
            active_policy=args.active_policy,
        )
        save_svec(args.out, merged)
        print(
            f"Merged {len(args.inputs)} vectors into {args.out}: "
            f"L={merged.n_layers}, D={merged.d_model}, "
            f"active={merged.n_active}/{merged.n_layers}, mode={merged.default_mode}"
        )
        return 0

    if args.command == "verify":
        summary = verify_files(
            normal_path=args.normal,
            trigger_path=args.trigger,
            vec_path=args.vec,
            model_path=args.model,
            llama_cli=resolve_llama_cli(args.llama_cli),
            server_off=args.server_off,
            server_on=args.server_on,
            preset_name=args.preset,
            alpha=args.alpha,
            mode=args.mode,
            n_predict=args.n_predict,
            seed=args.seed,
            expect_regex=args.expect_regex,
            extra_args=args.extra_arg,
        )
        print(format_verify_report(summary))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return 0 if summary["scorecard"]["overall_pass"] else 1

    parser.error(f"unknown command {args.command}")
    return 2


def cli_entry(argv: Sequence[str] | None = None) -> int:
    try:
        return main(argv)
    except (FileNotFoundError, ValueError, NotImplementedError, IOError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli_entry(sys.argv[1:]))
