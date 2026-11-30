"""clamp-steer: conditional clamped activation steering toolkit for llama.cpp."""

from .calibrate import (
    STEERING_PROFILES,
    calibrate_activations,
    calibrate_joint_r2,
    calibrate_svec,
    orthogonalize_against_bos,
    resolve_steering_profile,
)
from .extract import matrix_free_rank1_svd, matrix_free_rank2_svd
from .format import (
    ID_TO_MODE,
    MODE_TO_ID,
    SDUMP_MAGIC,
    SDUMP_VERSION,
    SVEC_MAGIC,
    SVEC_VERSION,
    SVEC_VERSION_V2,
    SteerVector,
    apply_steer_numpy,
    format_inspect_table,
    gram_schmidt_r2_fp64,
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

__version__ = "0.2.0"

__all__ = [
    "BUILTIN_PRESET_NAMES",
    "ID_TO_MODE",
    "MODE_TO_ID",
    "SDUMP_MAGIC",
    "SDUMP_VERSION",
    "SVEC_MAGIC",
    "SVEC_VERSION",
    "SVEC_VERSION_V2",
    "STEERING_PROFILES",
    "SteerVector",
    "__version__",
    "apply_steer_numpy",
    "calibrate_activations",
    "calibrate_joint_r2",
    "calibrate_svec",
    "check_preset_disjointness",
    "format_inspect_table",
    "gram_schmidt_r2_fp64",
    "inspect_svec",
    "list_presets",
    "load_heldout_coding",
    "load_preset",
    "load_sdump",
    "load_svec",
    "matrix_free_rank1_svd",
    "matrix_free_rank2_svd",
    "merge_svec",
    "orthogonalize_against_bos",
    "resolve_llama_cli",
    "resolve_steering_profile",
    "run_pipeline",
    "save_sdump",
    "save_svec",
]
