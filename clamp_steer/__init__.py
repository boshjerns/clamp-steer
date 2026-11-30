"""clamp-steer: conditional clamped activation steering toolkit for llama.cpp."""

from .calibrate import calibrate_activations, calibrate_svec, orthogonalize_against_bos
from .format import (
    ID_TO_MODE,
    MODE_TO_ID,
    SDUMP_MAGIC,
    SDUMP_VERSION,
    SVEC_MAGIC,
    SVEC_VERSION,
    SteerVector,
    apply_steer_numpy,
    format_inspect_table,
    inspect_svec,
    load_sdump,
    load_svec,
    merge_svec,
    save_sdump,
    save_svec,
)
from .pipeline import resolve_llama_cli, run_pipeline
from .presets import (
    BUILTIN_PRESET_NAMES,
    check_preset_disjointness,
    list_presets,
    load_heldout_coding,
    load_preset,
)

__version__ = "0.1.0"

__all__ = [
    "BUILTIN_PRESET_NAMES",
    "ID_TO_MODE",
    "MODE_TO_ID",
    "SDUMP_MAGIC",
    "SDUMP_VERSION",
    "SVEC_MAGIC",
    "SVEC_VERSION",
    "SteerVector",
    "__version__",
    "apply_steer_numpy",
    "calibrate_activations",
    "calibrate_svec",
    "check_preset_disjointness",
    "format_inspect_table",
    "inspect_svec",
    "list_presets",
    "load_heldout_coding",
    "load_preset",
    "load_sdump",
    "load_svec",
    "merge_svec",
    "orthogonalize_against_bos",
    "resolve_llama_cli",
    "run_pipeline",
    "save_sdump",
    "save_svec",
]
