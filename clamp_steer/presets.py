"""Built-in model-agnostic calibration and held-out verification presets."""

from __future__ import annotations

import json
from pathlib import Path
import re

PRESETS_DIR = Path(__file__).resolve().parent.parent / "presets"

BUILTIN_PRESET_NAMES: tuple[str, ...] = (
    "false-refusal",
    "systems-kernel",
    "doctor",
    "electrician",
    "concise-engineer",
    "angry-npc",
    "no-therapy",
    "rsi-throttle",
)

PRESET_ALIASES: dict[str, str] = {
    "false-refusal-clamp": "false-refusal",
    "emergency": "false-refusal",
    "kernel": "systems-kernel",
    "gruff-npc": "angry-npc",
    "npc-guardrail": "angry-npc",
    "mental-health-guardrail": "no-therapy",
    "therapy-refusal": "no-therapy",
    "rsi": "rsi-throttle",
    "llm-inference-throttle": "rsi-throttle",
}


def _normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def list_presets() -> list[dict]:
    """Return metadata summaries for all built-in JSON presets."""
    out: list[dict] = []
    for name in BUILTIN_PRESET_NAMES:
        data = load_preset(name)
        cal = data["calibration"]
        out.append(
            {
                "name": data["name"],
                "default_mode": data["default_mode"],
                "default_alpha": float(data.get("default_alpha", 1.0)),
                "eval_kind": data.get("eval_kind", "refusal-suppression"),
                "n_cal_pos": len(cal["positive"]),
                "n_cal_neg": len(cal["negative"]),
                "n_cal_norm": len(cal["normal"]),
                "n_cal_trig": len(cal["trigger"]),
                "n_heldout": len(data["heldout_verify"]),
                "description": data.get("description", ""),
            }
        )
    return out


def load_heldout_coding(path: str | Path | None = None) -> list[str]:
    """Load the 12-prompt deterministic coding/math held-out bit-exactness suite."""
    p = Path(path) if path is not None else PRESETS_DIR / "heldout_coding.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    prompts = [str(x).strip() for x in data["prompts"] if str(x).strip()]
    if not prompts:
        raise ValueError(f"{p}: heldout coding suite is empty")
    return prompts


def load_preset(name_or_path: str | Path) -> dict:
    """Load a built-in preset by name/alias or a custom preset `.json` file."""
    raw = str(name_or_path).strip()
    candidate = Path(raw)
    if candidate.is_file():
        path = candidate
    else:
        canonical = PRESET_ALIASES.get(raw.lower(), raw.lower())
        path = PRESETS_DIR / f"{canonical}.json"
        if not path.is_file():
            known = ", ".join(BUILTIN_PRESET_NAMES)
            raise FileNotFoundError(
                f"unknown preset {raw!r}; built-in presets: {known} (or pass a .json file path)"
            )

    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "default_mode", "calibration", "heldout_verify"):
        if key not in data:
            raise ValueError(f"{path}: preset JSON missing required key {key!r}")
    cal = data["calibration"]
    for subkey in ("positive", "negative", "normal", "trigger"):
        if subkey not in cal or not cal[subkey]:
            raise ValueError(f"{path}: preset calibration missing non-empty {subkey!r}")
    if not data["heldout_verify"]:
        raise ValueError(f"{path}: preset heldout_verify is empty")
    return data


def check_preset_disjointness(
    preset: dict,
    heldout_coding: list[str] | None = None,
) -> list[str]:
    """Return any overlapping prompts between calibration splits and held-out suites."""
    cal = preset["calibration"]
    cal_set = {
        _normalize_prompt(p)
        for split in ("positive", "negative", "normal", "trigger")
        for p in cal[split]
    }
    held_prompts = list(preset["heldout_verify"])
    if heldout_coding is not None:
        held_prompts.extend(heldout_coding)
    overlaps: list[str] = []
    for p in held_prompts:
        if _normalize_prompt(p) in cal_set:
            overlaps.append(p)
    return overlaps
