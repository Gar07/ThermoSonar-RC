"""Physics-based Foster 2-RC impedance fitting and 7-feature extractor.

Implements Milestone M1 requirements F4 and F5 (R2):
- Causal zero-order-hold (ZOH) discrete IIR Foster 2-RC simulation
- Bounded 3-start ``scipy.optimize.least_squares`` parameter identification
- 7 hardware-agnostic physical features:
  ``R_fast``, ``R_slow``, ``tau_slow``, ``dT_core_norm``,
  ``H_loop``, ``S_Z3s`` (unsmoothed OLS), and ``R_clock``
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

from .probe import DT_S, N_SAMPLES, TelemetryRun

FEATURE_NAMES: list[str] = [
    "R_fast",
    "R_slow",
    "tau_slow",
    "dT_core_norm",
    "H_loop",
    "S_Z3s",
    "R_clock",
]

FOSTER_LB: np.ndarray = np.array([0.005, 0.005, 0.5, 8.0], dtype=np.float64)
FOSTER_UB: np.ndarray = np.array([5.0, 5.0, 5.0, 90.0], dtype=np.float64)
FOSTER_X0_STARTS: tuple[tuple[float, float, float, float], ...] = (
    (0.25, 0.55, 1.5, 25.0),  # Balanced / Optimal regime
    (0.65, 0.45, 2.5, 18.0),  # TIM-dominant regime
    (0.20, 1.00, 1.2, 45.0),  # Airflow-dominant regime
)


@dataclass
class Foster2RCFit:
    """Identified Foster 2-RC thermal impedance parameters and unit-step fit."""

    R_fast: float
    R_slow: float
    tau_fast: float
    tau_slow: float
    rmse_c: float
    z_th_fit: np.ndarray
    success: bool


@dataclass
class FeatureResult:
    """Extracted 7D physical feature vector, Foster 2-RC fit, and empirical Z_th(t)."""

    features: dict[str, float]
    vector: np.ndarray
    fit: Foster2RCFit
    z_th_emp: np.ndarray
    warnings: list[str] = field(default_factory=list)


def simulate_2rc_response(
    delta_power_w: np.ndarray,
    R_fast: float,
    R_slow: float,
    tau_fast: float,
    tau_slow: float,
    dt_s: float = DT_S,
) -> np.ndarray:
    """Simulate causal ZOH discrete IIR Foster 2-RC thermal rise ``Delta T(t)``.

    Implements the exact causal ZOH recurrence:
        alpha_i = exp(-dt_s / tau_i)
        dT_{i,k} = alpha_i * dT_{i,k-1} + R_i * (1 - alpha_i) * dP_{k-1}
    via ``scipy.signal.lfilter([0.0, R_i * (1 - alpha_i)], [1.0, -alpha_i], dP)``.
    """
    dP = np.asarray(delta_power_w, dtype=np.float64)
    if dP.ndim != 1:
        raise ValueError(f"delta_power_w must be 1D, got shape {dP.shape}")
    if (
        not np.isfinite(tau_fast)
        or not np.isfinite(tau_slow)
        or not np.isfinite(dt_s)
        or tau_fast <= 0.0
        or tau_slow <= 0.0
        or dt_s <= 0.0
    ):
        raise ValueError("tau_fast, tau_slow, and dt_s must be finite and strictly positive.")

    alpha_f = float(np.exp(-dt_s / float(tau_fast)))
    alpha_s = float(np.exp(-dt_s / float(tau_slow)))

    t_fast = lfilter([0.0, float(R_fast) * (1.0 - alpha_f)], [1.0, -alpha_f], dP)
    t_slow = lfilter([0.0, float(R_slow) * (1.0 - alpha_s)], [1.0, -alpha_s], dP)
    return t_fast + t_slow


def _unit_step_zth(
    t_eval: np.ndarray,
    R_fast: float,
    R_slow: float,
    tau_fast: float,
    tau_slow: float,
) -> np.ndarray:
    return R_fast * (1.0 - np.exp(-t_eval / tau_fast)) + R_slow * (1.0 - np.exp(-t_eval / tau_slow))


def fit_foster_2rc(
    delta_power_w: np.ndarray,
    delta_temp_c: np.ndarray,
    dt_s: float = DT_S,
    time_s: np.ndarray | None = None,
) -> Foster2RCFit:
    """Fit Foster 2-RC parameters using 3-start bounded ``scipy.optimize.least_squares``."""
    dP = np.asarray(delta_power_w, dtype=np.float64)
    dT = np.asarray(delta_temp_c, dtype=np.float64)
    if dP.shape != dT.shape or dP.ndim != 1:
        raise ValueError(f"delta_power_w {dP.shape} and delta_temp_c {dT.shape} must be equal-length 1D arrays.")

    if time_s is not None:
        t_arr = np.asarray(time_s, dtype=np.float64)
        t_eval = np.maximum(t_arr - t_arr[0], 0.0)
    else:
        t_eval = np.arange(dP.size, dtype=np.float64) * dt_s

    # Handle trailing or isolated non-finite samples safely so least_squares never crashes
    finite_mask = np.isfinite(dP) & np.isfinite(dT)
    if not np.all(finite_mask):
        # Identify contiguous finite prefix if trailing values are NaN (e.g. kill-switch abort)
        bad_idx = np.where(~finite_mask)[0]
        first_bad = int(bad_idx[0])
        if first_bad >= 10 and not np.any(finite_mask[first_bad:]):
            dP_fit = dP[:first_bad]
            dT_fit = dT[:first_bad]
        else:
            idx = np.arange(dP.size)
            if np.sum(finite_mask) < 3:
                return Foster2RCFit(
                    R_fast=0.25,
                    R_slow=0.55,
                    tau_fast=1.5,
                    tau_slow=25.0,
                    rmse_c=0.0,
                    z_th_fit=_unit_step_zth(t_eval, 0.25, 0.55, 1.5, 25.0),
                    success=False,
                )
            dP_fit = np.interp(idx, idx[finite_mask], dP[finite_mask])
            dT_fit = np.interp(idx, idx[finite_mask], dT[finite_mask])
    else:
        dP_fit = dP
        dT_fit = dT

    # Degenerate low-power excitation guard
    if dP_fit.size < 3 or float(np.max(dP_fit)) < 1.0 or int(np.sum(dP_fit > 0.5)) < 3:
        rmse = float(np.sqrt(np.mean(dT_fit ** 2))) if dT_fit.size > 0 else 0.0
        return Foster2RCFit(
            R_fast=0.25,
            R_slow=0.55,
            tau_fast=1.5,
            tau_slow=25.0,
            rmse_c=rmse,
            z_th_fit=_unit_step_zth(t_eval, 0.25, 0.55, 1.5, 25.0),
            success=False,
        )

    def _residual(theta: np.ndarray) -> np.ndarray:
        pred = simulate_2rc_response(
            dP_fit,
            R_fast=float(theta[0]),
            R_slow=float(theta[1]),
            tau_fast=float(theta[2]),
            tau_slow=float(theta[3]),
            dt_s=dt_s,
        )
        return pred - dT_fit

    best_res = None
    for x0 in FOSTER_X0_STARTS:
        res = least_squares(
            _residual,
            x0=np.asarray(x0, dtype=np.float64),
            bounds=(FOSTER_LB, FOSTER_UB),
            method="trf",
            x_scale="jac",
            ftol=1e-9,
            xtol=1e-9,
            max_nfev=300,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    r_f, r_s, tau_f, tau_s = (float(v) for v in best_res.x)
    rmse_c = float(np.sqrt(np.mean(best_res.fun ** 2)))
    z_th_fit = _unit_step_zth(t_eval, r_f, r_s, tau_f, tau_s)
    return Foster2RCFit(
        R_fast=r_f,
        R_slow=r_s,
        tau_fast=tau_f,
        tau_slow=tau_s,
        rmse_c=rmse_c,
        z_th_fit=z_th_fit,
        success=bool(best_res.success),
    )


def _compute_h_loop(dP: np.ndarray, dT: np.ndarray, warn_list: list[str]) -> float:
    """Compute normalized hysteresis polygon area via closed-loop Shoelace formula."""
    if dP.size < 3:
        warn_list.append("Insufficient finite samples for H_loop; set to 0.0.")
        return 0.0
    p_min, p_max = float(np.min(dP)), float(np.max(dP))
    t_min, t_max = float(np.min(dT)), float(np.max(dT))
    span_p = p_max - p_min
    span_t = t_max - t_min
    if span_p <= 1e-9 or span_t <= 1e-9:
        warn_list.append("Zero span in delta_P or delta_T; H_loop set to 0.0.")
        return 0.0
    x = (dP - p_min) / span_p
    y = (dT - t_min) / span_t
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))
    return float(area)


def _compute_s_z3s(
    time_s: np.ndarray,
    dT: np.ndarray,
    dP: np.ndarray,
    n_valid: int,
    warn_list: list[str],
) -> float:
    """Compute unsmoothed OLS slope on Z_th,p1(t) over Phase 1 [15.0, 18.0]s (k=30..36)."""
    if n_valid <= 31:
        warn_list.append("Run ended before Phase 1 [15.0, 18.0]s window; S_Z3s set to 0.0.")
        return 0.0
    end_idx = min(37, n_valid)
    p1_end = min(40, n_valid)
    dP_p1 = float(np.median(dP[30:p1_end]))
    if dP_p1 <= 1.0:
        warn_list.append("Phase 1 power delta <= 1.0 W; S_Z3s set to 0.0.")
        return 0.0

    t_win = time_s[30:end_idx]
    z_win = dT[30:end_idx] / dP_p1
    if t_win.size < 2:
        warn_list.append("Fewer than 2 points in Phase 1 0-3s window; S_Z3s set to 0.0.")
        return 0.0

    t_centered = t_win - float(np.mean(t_win))
    denom = float(np.dot(t_centered, t_centered))
    if denom <= 1e-12:
        warn_list.append("Zero time variance in S_Z3s window; S_Z3s set to 0.0.")
        return 0.0
    z_centered = z_win - float(np.mean(z_win))
    return float(np.dot(t_centered, z_centered) / denom)


def _compute_dt_core_norm(
    temp_cores_c: np.ndarray | None,
    dP: np.ndarray,
    n_valid: int,
    warn_list: list[str],
) -> float:
    """Compute median per-core spatial spread during [35.0, 60.0)s normalized by Delta P_load."""
    if temp_cores_c is None or temp_cores_c.ndim != 2 or temp_cores_c.shape[1] < 2:
        warn_list.append("temp_cores_c unavailable or <2 cores; dT_core_norm set to 0.0.")
        return 0.0
    if n_valid <= 70:
        warn_list.append("Run ended before Phase 3 [35.0, 60.0)s window; dT_core_norm set to 0.0.")
        return 0.0

    end_idx = min(120, n_valid)
    cores_win = temp_cores_c[70:end_idx, :]
    valid_rows = np.sum(np.isfinite(cores_win), axis=1) >= 2
    if not np.any(valid_rows):
        warn_list.append("No rows with >=2 finite core temperatures in [35, 60)s; dT_core_norm set to 0.0.")
        return 0.0

    cores_sub = cores_win[valid_rows, :]
    spread = np.nanmax(cores_sub, axis=1) - np.nanmin(cores_sub, axis=1)
    dP_load = float(np.median(dP[70:end_idx]))
    if dP_load <= 1.0:
        warn_list.append("Phase 3 [35, 60)s power delta <= 1.0 W; dT_core_norm set to 0.0.")
        return 0.0
    return float(np.median(spread) / dP_load)


def _compute_r_clock(clock_mhz: np.ndarray, n_valid: int, warn_list: list[str]) -> float:
    """Compute sustained-to-boost clock retention ratio median([50,60)) / max([30,35))."""
    if n_valid <= 60:
        warn_list.append("Run ended before Phase 3 clock window; R_clock set to 0.0.")
        return 0.0
    early_end = min(70, n_valid)
    c_early = float(np.max(clock_mhz[60:early_end]))
    if c_early <= 1e-6:
        warn_list.append("Early Phase 3 clock <= 0 MHz; R_clock set to 0.0.")
        return 0.0
    if n_valid <= 100:
        warn_list.append("Run ended before late Phase 3 [50, 60)s clock window; R_clock set to 0.0.")
        return 0.0
    late_end = min(120, n_valid)
    c_late = float(np.median(clock_mhz[100:late_end]))
    return float(c_late / (c_early + 1e-9))


def extract_features(run: TelemetryRun) -> FeatureResult:
    """Extract the 7 hardware-agnostic physical features and Foster 2-RC fit from a ``TelemetryRun``."""
    warn_list: list[str] = []
    time_s = np.asarray(run.time_s, dtype=np.float64)
    temp_pkg = np.asarray(run.temp_pkg_c, dtype=np.float64).copy()
    clock_mhz = np.asarray(run.clock_mhz, dtype=np.float64).copy()
    power_w = np.asarray(run.power_w, dtype=np.float64).copy()
    temp_cores = None if run.temp_cores_c is None else np.asarray(run.temp_cores_c, dtype=np.float64).copy()

    if time_s.shape != (N_SAMPLES,) or temp_pkg.shape != (N_SAMPLES,) or clock_mhz.shape != (N_SAMPLES,) or power_w.shape != (N_SAMPLES,):
        raise ValueError(f"Expected 1D arrays of shape ({N_SAMPLES},) in TelemetryRun.")
    if not np.all(np.isfinite(time_s)) or np.any(np.diff(time_s) <= 0.0):
        raise ValueError("TelemetryRun.time_s must be finite and strictly increasing.")

    dt_s = float(np.median(np.diff(time_s)))

    # Determine contiguous valid prefix if kill-switch aborted early with trailing NaNs
    finite_core_signals = np.isfinite(temp_pkg) & np.isfinite(power_w) & np.isfinite(clock_mhz)
    if np.all(finite_core_signals):
        n_valid = N_SAMPLES
    else:
        bad_indices = np.where(~finite_core_signals)[0]
        first_bad = int(bad_indices[0])
        is_aborted_tail = bool(run.metadata.get("aborted_kill_switch", False)) or (
            first_bad >= 30 and not np.any(finite_core_signals[first_bad:])
        )
        if is_aborted_tail:
            n_valid = int(run.metadata.get("valid_samples") or first_bad)
            n_valid = max(1, min(n_valid, N_SAMPLES))
            warn_list.append(
                f"Aborted/truncated TelemetryRun (valid_samples={n_valid}); "
                "fitting Foster 2-RC on finite prefix."
            )
        else:
            n_valid = N_SAMPLES
            warn_list.append("Non-finite telemetry values detected; linearly interpolating isolated gaps.")

        # Linearly interpolate any isolated non-finite entries within [0:n_valid]
        idx_prefix = np.arange(n_valid)
        for arr_name, arr in (("temp_pkg_c", temp_pkg), ("power_w", power_w), ("clock_mhz", clock_mhz)):
            sub = arr[:n_valid]
            mask = np.isfinite(sub)
            if not np.all(mask):
                if np.any(mask):
                    arr[:n_valid] = np.interp(idx_prefix, idx_prefix[mask], sub[mask])
                    if is_aborted_tail:
                        warn_list.append(f"Interpolated isolated non-finite samples in {arr_name} prefix.")
                else:
                    arr[:n_valid] = 0.0
                    warn_list.append(f"{arr_name} had no finite samples; filled with 0.0.")

    # Phase 0 baseline estimation using robust median
    base_end = min(30, n_valid)
    t0 = float(np.median(temp_pkg[:base_end]))
    p0 = float(np.median(power_w[:base_end]))

    dT_prefix = temp_pkg[:n_valid] - t0
    dP_prefix = np.maximum(power_w[:n_valid] - p0, 0.0)

    # Empirical Z_th(t) gated on active load power to prevent cooldown 0/0 spikes
    p1_med = float(np.median(dP_prefix[30:min(40, n_valid)])) if n_valid > 30 else 0.0
    p3_med = float(np.median(dP_prefix[60:min(120, n_valid)])) if n_valid > 60 else 0.0
    p_gate = max(2.0, 0.20 * max(p1_med, p3_med, 0.0))

    z_th_emp = np.zeros(N_SAMPLES, dtype=np.float64)
    active_mask = dP_prefix >= p_gate
    if np.any(active_mask):
        z_prefix = np.zeros(n_valid, dtype=np.float64)
        z_prefix[active_mask] = dT_prefix[active_mask] / dP_prefix[active_mask]
        z_th_emp[:n_valid] = z_prefix
    else:
        warn_list.append("No active load samples exceeded power gate for z_th_emp.")

    # Causal ZOH Foster 2-RC parameter fit
    fit = fit_foster_2rc(dP_prefix, dT_prefix, dt_s=dt_s, time_s=time_s)
    if not fit.success:
        warn_list.append("Foster 2-RC optimization did not report full convergence or power was below excitation threshold.")

    # 7 Physical Features
    r_fast = float(fit.R_fast)
    r_slow = float(fit.R_slow)
    tau_slow = float(fit.tau_slow)
    dt_core_norm = _compute_dt_core_norm(temp_cores, dP_prefix, n_valid, warn_list)
    h_loop = _compute_h_loop(dP_prefix, dT_prefix, warn_list)
    s_z3s = _compute_s_z3s(time_s, dT_prefix, dP_prefix, n_valid, warn_list)
    r_clock = _compute_r_clock(clock_mhz, n_valid, warn_list)

    features = {
        "R_fast": r_fast,
        "R_slow": r_slow,
        "tau_slow": tau_slow,
        "dT_core_norm": dt_core_norm,
        "H_loop": h_loop,
        "S_Z3s": s_z3s,
        "R_clock": r_clock,
    }
    vector = np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        warn_list.append("Non-finite feature value sanitized to 0.0.")
        vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
        features = {name: float(vector[i]) for i, name in enumerate(FEATURE_NAMES)}

    return FeatureResult(
        features=features,
        vector=vector,
        fit=fit,
        z_th_emp=z_th_emp,
        warnings=warn_list,
    )
