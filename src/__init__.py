"""ThermoSonar-RC: Thermal-Transient RC Identification & Bottleneck Classification.

Keep package initialization lightweight and Windows ``spawn``-safe: use PEP 562
lazy exports so spawned burn workers never import GUI, plotting, SciPy, or OpenBLAS.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "2.2.0"

_EXPORTS: dict[str, tuple[str, str]] = {
    "SAMPLING_HZ": (".probe", "SAMPLING_HZ"),
    "DT_S": (".probe", "DT_S"),
    "N_SAMPLES": (".probe", "N_SAMPLES"),
    "DURATION_S": (".probe", "DURATION_S"),
    "PHASES": (".probe", "PHASES"),
    "TelemetryRun": (".probe", "TelemetryRun"),
    "check_baseline_lock": (".probe", "check_baseline_lock"),
    "compute_power_proxy": (".probe", "compute_power_proxy"),
    "parse_lhm_tree": (".probe", "parse_lhm_tree"),
    "fetch_lhm_snapshot": (".probe", "fetch_lhm_snapshot"),
    "load_csv_telemetry": (".probe", "load_csv_telemetry"),
    "run_dual_pulse_probe": (".probe", "run_dual_pulse_probe"),
    "FEATURE_NAMES": (".features", "FEATURE_NAMES"),
    "Foster2RCFit": (".features", "Foster2RCFit"),
    "FeatureResult": (".features", "FeatureResult"),
    "simulate_2rc_response": (".features", "simulate_2rc_response"),
    "fit_foster_2rc": (".features", "fit_foster_2rc"),
    "extract_features": (".features", "extract_features"),
    "CLASS_NAMES": (".models", "CLASS_NAMES"),
    "generate_synthetic_poc_dataset": (".models", "generate_synthetic_poc_dataset"),
    "build_track_a_models": (".models", "build_track_a_models"),
    "StaticPeakBaseline": (".models", "StaticPeakBaseline"),
    "DTW1NN": (".models", "DTW1NN"),
    "MiniRocketLite": (".models", "MiniRocketLite"),
    "evaluate_benchmarks": (".models", "evaluate_benchmarks"),
    "CONFORMAL_STATUSES": (".diagnose", "CONFORMAL_STATUSES"),
    "QUADRANT_THRESHOLD": (".diagnose", "QUADRANT_THRESHOLD"),
    "DiagnosticReport": (".diagnose", "DiagnosticReport"),
    "RepasteReport": (".diagnose", "RepasteReport"),
    "ThermalDiagnosticEngine": (".diagnose", "ThermalDiagnosticEngine"),
    "IntrinsicBenchmarkResult": (".self_benchmark", "IntrinsicBenchmarkResult"),
    "run_intrinsic_self_benchmark": (".self_benchmark", "run_intrinsic_self_benchmark"),
    "compare_multi_device_runs": (".self_benchmark", "compare_multi_device_runs"),
    "DEVICE_PROFILES": (".device_normalization", "DEVICE_PROFILES"),
    "DESKTOP_2RC_REFERENCE_TAG": (".device_normalization", "DESKTOP_2RC_REFERENCE_TAG"),
    "NormalizationSummary": (".device_normalization", "NormalizationSummary"),
    "detect_device_profile": (".device_normalization", "detect_device_profile"),
    "evaluate_effective_baseline_lock": (".device_normalization", "evaluate_effective_baseline_lock"),
    "normalize_run_and_extract_features": (".device_normalization", "normalize_run_and_extract_features"),
    "build_calibrated_desktop_engine": (".device_normalization", "build_calibrated_desktop_engine"),
}

__all__ = ["__version__", *_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        rel_mod, attr = _EXPORTS[name]
        mod = import_module(rel_mod, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
