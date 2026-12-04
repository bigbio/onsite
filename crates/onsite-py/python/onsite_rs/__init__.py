"""Pure-Rust PTM site localization (AScore, PhosphoRS, LucXor, decoy-AA FLR) for Python.

Zero PyOpenMS runtime dependency. Supports ``idParquet``, ``idXML``, and ``mzIdentML``
inputs and outputs directly via the native ``_onsite_rs`` Rust extension module.
"""

from ._onsite_rs import (
    __version__,
    compute_decoy_flr,
    convert_identifications,
    detect_format,
    openms_to_unimod,
    run_all,
    run_ascore,
    run_lucxor,
    run_phosphors,
    score_ascore,
    score_phosphors,
    theoretical_spectrum,
    unimod_to_openms,
)

__all__ = [
    "__version__",
    "compute_decoy_flr",
    "convert_identifications",
    "detect_format",
    "openms_to_unimod",
    "run_all",
    "run_ascore",
    "run_lucxor",
    "run_phosphors",
    "score_ascore",
    "score_phosphors",
    "theoretical_spectrum",
    "unimod_to_openms",
]
