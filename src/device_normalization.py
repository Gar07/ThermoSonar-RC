"""Hardware Form-Factor Detection, Sensor Signal Normalization & Desktop 2-RC Reference.

Provides non-destructive normalization for heterogeneous real-world CPUs and 1 Hz
telemetry pollers (LibreHardwareMonitor / HWiNFO64) without altering canonical raw
``TelemetryRun`` recordings or synthetic PoC benchmarks:

1. Automatic form-factor detection (``auto | laptop | desktop | raw``)
2. Detrended baseline stability lock (separating smooth passive cooling drift from noise)
3. Idle single-core Windows background boost suppression (``CPU Package = max(cores)``)
4. Adaptive LHM 1 Hz RAPL power-to-DTS lag & phase-edge boxcar straddle alignment
5. Hybrid P/E-core active-cluster spatial spread & non-thermal PL2 -> PL1 clock governance
6. Cached Desktop 2-RC Split Conformal reference engine (``DESKTOP_2RC_REFERENCE``)

Zero GUI/plotting imports and zero forbidden dependencies (Windows ``spawn``-safe).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from .diagnose import ThermalDiagnosticEngine
from .features import (
    FEATURE_NAMES,
    FeatureResult,
    extract_features,
    fit_foster_2rc,
    simulate_2rc_response,
)
from .models import CLASS_NAMES, DATASET_ORIGIN_SYNTHETIC_POC
from .probe import DT_S, N_SAMPLES, TelemetryRun

DEVICE_PROFILES: tuple[str, ...] = ("auto", "laptop", "desktop", "raw")
DESKTOP_2RC_REFERENCE_TAG: str = "DESKTOP_2RC_REFERENCE"

_MOBILE_CPU_RE = re.compile(
    r"(?:"
    r"\b\d{3,5}(?:U|P|H|HX|HS|HK|G[1-7]|Y|M|HQ|MQ)\b"
    r"|\bRyzen\s+[3579]\s+\d{4}(?:U|H|HS|HX)\b"
    r"|\bCore\s+Ultra\s+[579]\s+\d{3}(?:U|H|V|HX)\b"
    r"|\b(?:mobile|laptop)\b"
    r")",
    flags=re.IGNORECASE,
)

_DESKTOP_CPU_RE = re.compile(
    r"(?:"
    r"\bi[3579]-\d{4,5}(?:K|KF|KS|F|T|S)?\b"
    r"|\bCore\s+Ultra\s+[579]\s+2\d{2}(?:K|KF|KS|F|T)?\b"
    r"|\bRyzen\s+[3579]\s+\d{4}(?:X|XT|X3D|G|GT|F)?\b"
    r"|\b(?:Xeon|Threadripper|EPYC)\b"
    r")",
    flags=re.IGNORECASE,
)

_DESKTOP_REFERENCE_PROFILES: dict[str, dict[str, Any]] = {
    "Desktop_A_Mainstream65W": {
        "cpu_model": "Intel Core i5-12400 (Desktop 65W Reference)",
        "p_idle": 10.0,
        "p_load": 64.0,
        "t_ambient": 44.0,
        "clock_base": 2500.0,
        "clock_boost": 4000.0,
        "r_fast_scale": 1.02,
        "r_slow_scale": 0.50,
        "tau_slow_scale": 0.72,
    },
    "Desktop_B_Hybrid75W": {
        "cpu_model": "Intel Core i7-12700 (Desktop Hybrid 75W Reference)",
        "p_idle": 11.0,
        "p_load": 73.0,
        "t_ambient": 48.0,
        "clock_base": 2100.0,
        "clock_boost": 3300.0,
        "r_fast_scale": 0.96,
        "r_slow_scale": 0.44,
        "tau_slow_scale": 0.66,
    },
    "Desktop_C_Tower125W": {
        "cpu_model": "AMD Ryzen 9 7900X (Desktop Tower 125W Reference)",
        "p_idle": 18.0,
        "p_load": 115.0,
        "t_ambient": 47.0,
        "clock_base": 3700.0,
        "clock_boost": 5100.0,
        "r_fast_scale": 0.86,
        "r_slow_scale": 0.36,
        "tau_slow_scale": 0.62,
    },
}

_DESKTOP_THERMAL_PRIORS: dict[str, dict[str, float]] = {
    "Optimal": {
        "r_fast": 0.22,
        "r_slow": 0.35,
        "tau_fast": 0.75,
        "tau_slow": 18.0,
        "skew_pw": 0.040,
        "clk_drop": 0.035,
        "droop": 0.04,
    },
    "Airflow_Bottleneck": {
        "r_fast": 0.24,
        "r_slow": 1.25,
        "tau_fast": 1.15,
        "tau_slow": 56.0,
        "skew_pw": 0.055,
        "clk_drop": 0.24,
        "droop": 0.20,
    },
    "TIM_Degraded": {
        "r_fast": 0.78,
        "r_slow": 0.39,
        "tau_fast": 2.20,
        "tau_slow": 22.0,
        "skew_pw": 0.165,
        "clk_drop": 0.11,
        "droop": 0.09,
    },
    "Compound_Critical": {
        "r_fast": 0.88,
        "r_slow": 1.35,
        "tau_fast": 2.50,
        "tau_slow": 62.0,
        "skew_pw": 0.195,
        "clk_drop": 0.34,
        "droop": 0.28,
    },
}

_DESKTOP_ENGINE_CACHE: dict[int, ThermalDiagnosticEngine] = {}


@dataclass
class NormalizationSummary:
    """Transparent summary of device profile resolution and signal normalization."""

    requested_profile: str
    resolved_profile: str
    is_hybrid_multicore: bool
    n_cores_detected: int
    idle_spikes_suppressed: int
    rapl_lag_samples: int
    rapl_lag_seconds: float
    rapl_1hz_desmeared: bool
    pl2_power_governed_clock: bool
    raw_baseline_locked: bool
    raw_baseline_sigma_c: float
    detrended_baseline_sigma_c: float
    baseline_drift_c_per_s: float
    effective_baseline_locked: bool
    raw_fit_rmse_c: float
    normalized_fit_rmse_c: float
    notes: list[str] = field(default_factory=list)


def _normalize_profile_arg(requested: str | None) -> str:
    prof = str(requested or "auto").strip().lower()
    if prof not in DEVICE_PROFILES:
        raise ValueError(
            f"Unsupported device_profile {requested!r}; expected one of {DEVICE_PROFILES}."
        )
    return prof


def detect_device_profile(
    run_or_info: TelemetryRun | dict[str, Any],
    requested: str = "auto",
) -> str:
    """Resolve effective device profile (``laptop | desktop | raw``)."""
    prof = _normalize_profile_arg(requested)
    if prof != "auto":
        return prof

    if isinstance(run_or_info, TelemetryRun):
        meta = run_or_info.metadata or {}
        if (
            str(meta.get("data_origin", "")) == DATASET_ORIGIN_SYNTHETIC_POC
            or str(meta.get("power_source", "")) == "synthetic"
        ):
            return "laptop"

        cpu_model = str(meta.get("cpu_model", "") or "")
        is_mobile = bool(_MOBILE_CPU_RE.search(cpu_model))
        is_desktop_cpu = (not is_mobile) and bool(_DESKTOP_CPU_RE.search(cpu_model))
        n_cores = (
            int(run_or_info.temp_cores_c.shape[1])
            if (run_or_info.temp_cores_c is not None and run_or_info.temp_cores_c.ndim == 2)
            else 0
        )

        power_source = str(meta.get("power_source", "sensor"))
        dp_sust = 0.0
        if power_source == "sensor":
            pwr = np.asarray(run_or_info.power_w, dtype=np.float64)
            p0_vals = pwr[: min(30, pwr.size)]
            p0_vals = p0_vals[np.isfinite(p0_vals)]
            p3_vals = pwr[65 : min(120, pwr.size)]
            p3_vals = p3_vals[np.isfinite(p3_vals)]
            if p0_vals.size > 0 and p3_vals.size > 0:
                dp_sust = float(np.median(p3_vals) - np.median(p0_vals))

        if (not is_mobile) and (
            is_desktop_cpu
            or dp_sust > 55.0
            or (n_cores >= 8 and dp_sust >= 48.0)
        ):
            return "desktop"
        return "laptop"

    if isinstance(run_or_info, dict):
        cpu_model = str(run_or_info.get("cpu_model", "") or "")
        is_mobile = bool(_MOBILE_CPU_RE.search(cpu_model))
        is_desktop_cpu = (not is_mobile) and bool(_DESKTOP_CPU_RE.search(cpu_model))
        logical_cores = int(run_or_info.get("logical_cores") or 0)
        if (not is_mobile) and (is_desktop_cpu or logical_cores >= 16):
            return "desktop"
        return "laptop"

    return "laptop"


def evaluate_effective_baseline_lock(
    run: TelemetryRun,
    threshold_c: float = 0.5,
) -> tuple[bool, float, float, float, bool]:
    """Evaluate Phase 0 baseline stability separating smooth passive cooling from noise.

    Returns ``(effective_locked, raw_sigma_c, detrended_sigma_c, slope_c_per_s, used_detrend_relaxation)``.
    Honors explicit metadata overrides when ``baseline_sigma_c`` differs from array std by > 0.25 C.
    """
    meta = run.metadata or {}
    temp = np.asarray(run.temp_pkg_c, dtype=np.float64)
    p0 = temp[: min(30, temp.size)]
    vals = p0[np.isfinite(p0)]

    meta_locked = meta.get("baseline_locked")
    meta_sigma_raw = meta.get("baseline_sigma_c")
    meta_sigma: float | None = None
    if meta_sigma_raw is not None:
        try:
            ms_f = float(meta_sigma_raw)
            if np.isfinite(ms_f):
                meta_sigma = ms_f
        except (TypeError, ValueError):
            meta_sigma = None

    if vals.size == 0:
        sig = meta_sigma if meta_sigma is not None else float("nan")
        return bool(meta_locked) if meta_locked is not None else False, sig, sig, 0.0, False

    arr_sigma = float(np.std(vals, ddof=0))
    if meta_sigma is not None and abs(meta_sigma - arr_sigma) > 0.25:
        eff = bool(meta_locked) if meta_locked is not None else bool(meta_sigma < threshold_c)
        return eff, meta_sigma, meta_sigma, 0.0, False

    if vals.size >= 3:
        t_p0 = np.arange(vals.size, dtype=np.float64) * DT_S
        slope, intercept = np.polyfit(t_p0, vals, 1)
        det_sigma = float(np.std(vals - (slope * t_p0 + intercept), ddof=0))
    else:
        slope = 0.0
        det_sigma = arr_sigma

    max_step = float(np.max(np.abs(np.diff(vals)))) if vals.size >= 2 else 0.0
    raw_locked = bool(arr_sigma < threshold_c)
    drift_ok = bool((det_sigma < threshold_c) and (-0.40 <= float(slope) <= 0.05) and (max_step <= 1.5))
    eff_locked = bool(raw_locked or drift_ok)
    used_detrend = bool((not raw_locked) and drift_ok)
    return eff_locked, arr_sigma, det_sigma, float(slope), used_detrend


def suppress_idle_single_core_spikes(run: TelemetryRun) -> tuple[np.ndarray, int]:
    """Suppress isolated single-core Windows background spikes during idle phases.

    Never modifies active Dual-Pulse load phases ``[30:40]`` or ``[60:120]``, and
    only activates when ``>= 4`` individual core temperatures are available.
    """
    temp_clean = np.asarray(run.temp_pkg_c, dtype=np.float64).copy()
    cores = run.temp_cores_c
    if cores is None:
        return temp_clean, 0

    cores_arr = np.asarray(cores, dtype=np.float64)
    if cores_arr.ndim != 2 or cores_arr.shape[0] != temp_clean.size or cores_arr.shape[1] < 4:
        return temp_clean, 0

    load = np.asarray(run.cpu_load_pct, dtype=np.float64)
    load_sched = np.zeros(temp_clean.size, dtype=bool)
    load_sched[30 : min(40, temp_clean.size)] = True
    load_sched[60 : min(120, temp_clean.size)] = True

    n_suppressed = 0
    for k in range(temp_clean.size):
        if load_sched[k]:
            continue
        if not np.isfinite(temp_clean[k]) or (k < load.size and np.isfinite(load[k]) and load[k] >= 18.0):
            continue
        row = cores_arr[k]
        fin = row[np.isfinite(row)]
        if fin.size < 4:
            continue
        row_med = float(np.median(fin))
        if (temp_clean[k] - row_med) > 6.0:
            temp_clean[k] = float(np.percentile(fin, 75.0))
            n_suppressed += 1

    return temp_clean, n_suppressed


def normalize_run_and_extract_features(
    run: TelemetryRun,
    device_profile: str = "auto",
) -> tuple[TelemetryRun, FeatureResult, NormalizationSummary]:
    """Non-destructively normalize real telemetry for Desktop/Hybrid/1 Hz sensors and extract features."""
    req_profile = _normalize_profile_arg(device_profile)
    raw_feat = extract_features(run)
    resolved = detect_device_profile(run, req_profile)

    eff_locked, raw_sigma, det_sigma, drift_slope, used_detrend = evaluate_effective_baseline_lock(
        run, threshold_c=0.5
    )
    raw_locked = bool(
        run.metadata.get("baseline_locked")
        if "baseline_locked" in run.metadata
        else (np.isfinite(raw_sigma) and raw_sigma < 0.5)
    )
    n_cores = (
        int(run.temp_cores_c.shape[1])
        if (run.temp_cores_c is not None and run.temp_cores_c.ndim == 2)
        else 0
    )
    is_hybrid = bool(n_cores >= 10)

    meta = run.metadata or {}
    bypass = (
        resolved == "raw"
        or str(meta.get("data_origin", "")) == DATASET_ORIGIN_SYNTHETIC_POC
        or str(meta.get("power_source", "")) == "synthetic"
        or bool(meta.get("aborted_kill_switch", False))
        or bool(meta.get("aborted_user_cancel", False))
    )

    if bypass:
        summary = NormalizationSummary(
            requested_profile=req_profile,
            resolved_profile=resolved,
            is_hybrid_multicore=is_hybrid,
            n_cores_detected=n_cores,
            idle_spikes_suppressed=0,
            rapl_lag_samples=0,
            rapl_lag_seconds=0.0,
            rapl_1hz_desmeared=False,
            pl2_power_governed_clock=False,
            raw_baseline_locked=raw_locked,
            raw_baseline_sigma_c=float(raw_sigma),
            detrended_baseline_sigma_c=float(det_sigma),
            baseline_drift_c_per_s=float(drift_slope),
            effective_baseline_locked=bool(raw_locked if resolved == "raw" else eff_locked),
            raw_fit_rmse_c=float(raw_feat.fit.rmse_c),
            normalized_fit_rmse_c=float(raw_feat.fit.rmse_c),
            notes=[],
        )
        return run, raw_feat, summary

    notes: list[str] = []
    if used_detrend:
        notes.append(
            f"Baseline Phase 0 detrended (passive cooling drift {drift_slope:+.2f} C/s): "
            f"sigma {raw_sigma:.2f} C -> {det_sigma:.2f} C (< 0.50 C)."
        )

    # 1. Suppress isolated single-core Windows background spikes during idle windows
    temp_clean, n_spikes = suppress_idle_single_core_spikes(run)
    if n_spikes > 0:
        notes.append(
            f"Filtered {n_spikes} isolated idle single-core boost spike(s) (> 6 C above core median)."
        )

    # 2. Adaptive LHM 1 Hz RAPL power-to-DTS lag & phase-edge boxcar straddle alignment
    pwr_raw = np.asarray(run.power_w, dtype=np.float64).copy()
    pwr_best = pwr_raw.copy()
    best_lag = 0
    best_desmear = False
    power_source = str(meta.get("power_source", "sensor"))
    time_s = np.asarray(run.time_s, dtype=np.float64)
    dt_s = float(np.median(np.diff(time_s))) if time_s.size >= 2 else DT_S

    if (
        power_source == "sensor"
        and temp_clean.size == N_SAMPLES
        and pwr_raw.size == N_SAMPLES
        and np.all(np.isfinite(temp_clean))
        and np.all(np.isfinite(pwr_raw))
    ):
        t0_c = float(np.median(temp_clean[:30]))
        dT_c = temp_clean - t0_c
        dP_0 = np.maximum(pwr_raw - float(np.median(pwr_raw[:30])), 0.0)
        fit_0 = fit_foster_2rc(dP_0, dT_c, dt_s=dt_s, time_s=time_s)
        best_rmse = float(fit_0.rmse_c)
        rmse_0 = float(fit_0.rmse_c)

        for lag in (-1, -2, -3):
            sh = -lag
            p_cand = np.concatenate([pwr_raw[sh:], np.repeat(pwr_raw[-1], sh)])
            for desmear in (False, True):
                p_try = p_cand.copy()
                if desmear:
                    for s_i in (30, 40, 60, 120):
                        if s_i + 2 < p_try.size:
                            p_try[s_i : s_i + 2] = p_try[s_i + 2]
                dp_try = np.maximum(p_try - float(np.median(p_try[:30])), 0.0)
                f_try = fit_foster_2rc(dp_try, dT_c, dt_s=dt_s, time_s=time_s)
                if (
                    f_try.rmse_c < best_rmse - 0.05
                    and f_try.rmse_c < rmse_0 - 0.15
                    and f_try.rmse_c < 0.88 * rmse_0
                ):
                    best_rmse = float(f_try.rmse_c)
                    pwr_best = p_try
                    best_lag = lag
                    best_desmear = desmear

        if best_lag != 0:
            ds_txt = " + 1 Hz straddle de-smearing" if best_desmear else ""
            notes.append(
                f"Compensated LHM RAPL power lag ({best_lag * dt_s:+.1f}s{ds_txt}): "
                f"Fit RMSE {raw_feat.fit.rmse_c:.2f} C -> {best_rmse:.2f} C."
            )

    # 3. Build normalized TelemetryRun copy (leaving caller's original run untouched)
    norm_meta = dict(meta)
    norm_meta.update(
        {
            "device_profile": resolved,
            "effective_baseline_locked": bool(eff_locked),
            "baseline_sigma_detrended_c": float(det_sigma),
            "baseline_drift_c_per_s": float(drift_slope),
            "rapl_lag_samples": int(best_lag),
            "rapl_1hz_desmeared": bool(best_desmear),
            "idle_spikes_suppressed": int(n_spikes),
            "normalization_notes": list(notes),
        }
    )
    norm_run = TelemetryRun(
        time_s=time_s.copy(),
        temp_pkg_c=temp_clean,
        temp_cores_c=None if run.temp_cores_c is None else np.asarray(run.temp_cores_c, dtype=np.float64).copy(),
        clock_mhz=np.asarray(run.clock_mhz, dtype=np.float64).copy(),
        power_w=pwr_best,
        cpu_load_pct=np.asarray(run.cpu_load_pct, dtype=np.float64).copy(),
        metadata=norm_meta,
    )

    feat_res = extract_features(norm_run)
    feats = dict(feat_res.features)

    p0_best = float(np.nanmedian(pwr_best[:30]))
    dP_best = np.maximum(pwr_best - p0_best, 0.0)

    # 4. Hybrid P/E-core active-cluster spatial spread (>= 10 cores)
    if is_hybrid and norm_run.temp_cores_c is not None and norm_run.temp_cores_c.ndim == 2:
        cores_win = norm_run.temp_cores_c[70:120, :]
        valid_rows = np.sum(np.isfinite(cores_win), axis=1) >= 4
        dP_load = float(np.nanmedian(dP_best[70:120]))
        if np.any(valid_rows) and dP_load > 1.0:
            c_sub = cores_win[valid_rows, :]
            spread = np.nanpercentile(c_sub, 95.0, axis=1) - np.nanpercentile(c_sub, 40.0, axis=1)
            dt_core_hybrid = float(np.median(spread) / dP_load)
            if np.isfinite(dt_core_hybrid):
                feats["dT_core_norm"] = max(0.0, dt_core_hybrid)
                notes.append(
                    f"Hybrid {n_cores}-core active-cluster skew (P95-P40): "
                    f"dT_core_norm {raw_feat.features['dT_core_norm']:.4f} -> {feats['dT_core_norm']:.4f} C/W."
                )

    # 5. Non-thermal PL2 -> PL1 BIOS power-limit clock governance guard
    pl2_governed = False
    kill_sw = float(meta.get("kill_switch_c") or 95.0)
    p3_temps = temp_clean[60:120]
    p3_temps_fin = p3_temps[np.isfinite(p3_temps)]
    t_peak_p3 = float(np.percentile(p3_temps_fin, 95.0)) if p3_temps_fin.size > 0 else 95.0
    dp_burst = float(np.nanmax(dP_best[60:70])) if np.any(np.isfinite(dP_best[60:70])) else 0.0
    dp_sust = float(np.nanmedian(dP_best[75:120])) if np.any(np.isfinite(dP_best[75:120])) else 0.0
    if t_peak_p3 < min(82.0, kill_sw - 13.0) and dp_sust > 1.0 and dp_burst > 1.15 * dp_sust:
        c_pl1_win = norm_run.clock_mhz[72:84]
        c_late_win = norm_run.clock_mhz[100:120]
        if np.any(np.isfinite(c_pl1_win)) and np.any(np.isfinite(c_late_win)):
            c_pl1 = float(np.nanmax(c_pl1_win))
            c_late = float(np.nanmedian(c_late_win))
            if c_pl1 > 1e-6:
                r_clk_eff = float(min(1.0, c_late / (c_pl1 + 1e-9)))
                feats["R_clock"] = r_clk_eff
                pl2_governed = True
                notes.append(
                    f"Detected non-thermal PL2->PL1 power limit (T_peak={t_peak_p3:.1f} C < 82 C): "
                    f"thermal clock retention R_clock={r_clk_eff:.3f}."
                )

    norm_run.metadata["normalization_notes"] = list(notes)
    vec = np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        feats = {name: float(vec[i]) for i, name in enumerate(FEATURE_NAMES)}
    feat_res = replace(feat_res, features=feats, vector=vec)

    summary = NormalizationSummary(
        requested_profile=req_profile,
        resolved_profile=resolved,
        is_hybrid_multicore=is_hybrid,
        n_cores_detected=n_cores,
        idle_spikes_suppressed=int(n_spikes),
        rapl_lag_samples=int(best_lag),
        rapl_lag_seconds=round(float(best_lag * dt_s), 2),
        rapl_1hz_desmeared=bool(best_desmear),
        pl2_power_governed_clock=bool(pl2_governed),
        raw_baseline_locked=bool(raw_locked),
        raw_baseline_sigma_c=float(raw_sigma),
        detrended_baseline_sigma_c=float(det_sigma),
        baseline_drift_c_per_s=float(drift_slope),
        effective_baseline_locked=bool(eff_locked),
        raw_fit_rmse_c=float(raw_feat.fit.rmse_c),
        normalized_fit_rmse_c=float(feat_res.fit.rmse_c),
        notes=notes,
    )
    return norm_run, feat_res, summary


def build_calibrated_desktop_engine(
    seed: int = 42,
    n_per_class_per_desktop: int = 28,
) -> ThermalDiagnosticEngine:
    """Build and cache a Split-Conformal ThermalDiagnosticEngine calibrated for Desktop PCs."""
    cache_key = int(seed)
    if n_per_class_per_desktop == 28 and cache_key in _DESKTOP_ENGINE_CACHE:
        return _DESKTOP_ENGINE_CACHE[cache_key]

    rng = np.random.default_rng(int(seed))
    time_s = np.arange(N_SAMPLES, dtype=np.float64) * DT_S
    rows: list[np.ndarray] = []
    y_list: list[str] = []

    for prof in _DESKTOP_REFERENCE_PROFILES.values():
        for cls in CLASS_NAMES:
            pr = _DESKTOP_THERMAL_PRIORS[cls]
            for _ in range(int(n_per_class_per_desktop)):
                rf = float(np.clip(pr["r_fast"] * prof["r_fast_scale"] * rng.normal(1.0, 0.09), 0.05, 3.5))
                rs = float(np.clip(pr["r_slow"] * prof["r_slow_scale"] * rng.normal(1.0, 0.10), 0.06, 3.5))
                tf = float(np.clip(pr["tau_fast"] * rng.normal(1.0, 0.20), 0.5, 4.5))
                ts = float(np.clip(pr["tau_slow"] * prof["tau_slow_scale"] * rng.normal(1.0, 0.11), 8.5, 85.0))
                p0 = float(max(4.0, prof["p_idle"] + rng.normal(0.0, 0.5)))
                pl = float(max(p0 + 20.0, prof["p_load"] + rng.normal(0.0, 3.0)))
                pl2_mult = float(rng.uniform(1.00, 1.48))
                pl2_len = int(rng.integers(2, 6))
                droop = float(np.clip(pr["droop"] + rng.normal(0.0, 0.015), 0.01, 0.45))
                clk_drop = float(np.clip(pr["clk_drop"] + rng.normal(0.0, 0.018), 0.01, 0.50))
                skew_pw = float(max(0.008, pr["skew_pw"] * rng.normal(1.0, 0.11)))

                pwr = np.full(N_SAMPLES, p0, dtype=np.float64) + rng.normal(0.0, 0.45, N_SAMPLES)
                pwr[30 : 30 + pl2_len] = pl * pl2_mult + rng.normal(0.0, 1.0, pl2_len)
                pwr[30 + pl2_len : 40] = pl + rng.normal(0.0, 0.8, 10 - pl2_len)
                pwr[60 : 60 + pl2_len] = pl * pl2_mult + rng.normal(0.0, 1.0, pl2_len)
                pwr[60 + pl2_len : 70] = pl + rng.normal(0.0, 0.8, 10 - pl2_len)
                pwr[70:120] = pl * (1.0 - np.linspace(0.0, droop, 50)) + rng.normal(0.0, 1.0, 50)
                pwr = np.maximum(pwr, 2.0)

                dP = np.maximum(pwr - p0, 0.0)
                dT = simulate_2rc_response(dP, rf, rs, tf, ts, dt_s=DT_S)
                drift = float(rng.uniform(0.0, 2.5)) * np.exp(-time_s / 12.0)
                t_pkg = prof["t_ambient"] + drift + dT + rng.normal(0.0, 0.40, N_SAMPLES)
                if rng.random() < 0.75:
                    t_pkg = np.round(t_pkg)

                clk = np.full(N_SAMPLES, float(prof["clock_base"]) * 0.65, dtype=np.float64)
                clk[30:40] = float(prof["clock_boost"])
                clk[60:70] = float(prof["clock_boost"])
                clk[70:120] = float(prof["clock_boost"]) * (1.0 - np.linspace(0.0, clk_drop, 50)) + rng.normal(
                    0.0, 15.0, 50
                )

                dp_s = max(float(np.median(dP[70:120])), 1.0)
                offsets = np.linspace(-0.5 * skew_pw * dp_s, 0.5 * skew_pw * dp_s, 6)
                lm = np.zeros(N_SAMPLES, dtype=np.float64)
                lm[30:40] = 0.7
                lm[60:120] = 1.0
                cores = t_pkg[:, None] + lm[:, None] * offsets[None, :]

                r_obj = TelemetryRun(
                    time_s=time_s,
                    temp_pkg_c=t_pkg,
                    temp_cores_c=cores,
                    clock_mhz=clk,
                    power_w=pwr,
                    cpu_load_pct=np.where(lm > 0.0, 98.0, 2.0),
                    metadata={"data_origin": DESKTOP_2RC_REFERENCE_TAG, "power_source": "synthetic"},
                )
                fr = extract_features(r_obj)
                rows.append(fr.vector)
                y_list.append(cls)

    x_mat = np.vstack(rows)
    y_arr = np.asarray(y_list, dtype=str)
    idx = np.arange(len(y_arr))
    i_tr_cal, _ = train_test_split(idx, test_size=0.25, stratify=y_arr, random_state=int(seed))
    i_tr, i_cal = train_test_split(i_tr_cal, test_size=0.40, stratify=y_arr[i_tr_cal], random_state=int(seed))

    engine = ThermalDiagnosticEngine(alpha=0.10, random_state=int(seed))
    engine.fit(x_mat[i_tr], y_arr[i_tr])
    engine.calibrate(x_mat[i_cal], y_arr[i_cal])

    if n_per_class_per_desktop == 28:
        _DESKTOP_ENGINE_CACHE[cache_key] = engine
    return engine
