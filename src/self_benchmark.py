"""Standalone Hardware-Independent Self-Benchmarking & Cross-Device Comparison.

Evaluates any single laptop or desktop PC from one 90s Dual-Pulse capture WITHOUT
requiring an external multi-device training dataset by combining:
  1. Power-normalized Foster 2-RC mode decoupling (R_fast vs R_slow, tau_slow)
  2. Sublinear forced-convection envelope scaling: s_P = clip((38 / dP_sust)^0.38, 0.55, 1.55)
  3. Dimensionless self-ratios: modal partition phi_fast, 30s cooldown recovery eta_cool,
     thermal headroom, and sustained clock retention R_clock.

Zero GUI/plotting imports and zero forbidden dependencies (Windows spawn-safe).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .device_normalization import detect_device_profile, suppress_idle_single_core_spikes
from .features import FeatureResult
from .probe import TelemetryRun


@dataclass
class IntrinsicBenchmarkResult:
    """Zero-dataset physical self-benchmark output for a single thermal probe run."""

    verdict: str
    tim_health_self: float
    airflow_health_self: float
    composite_efficiency: float
    power_regime: str
    sustained_delta_power_w: float
    convective_scale_factor: float
    modal_partition_phi: float
    cooldown_efficiency_eta: float
    thermal_headroom_pct: float
    clock_retention: float
    summary: str
    device_profile: str = "laptop"


def _safe_nan_stat(arr: np.ndarray, fn: Any, fallback: float) -> float:
    vals = np.asarray(arr, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float(fallback)
    return float(fn(vals))


def run_intrinsic_self_benchmark(
    run: TelemetryRun,
    feat_res: FeatureResult,
    device_profile: str = "auto",
) -> IntrinsicBenchmarkResult:
    """Compute device-independent standalone thermal health scores without external datasets."""
    meta = run.metadata or {}
    if device_profile == "auto" and meta.get("device_profile") in {"laptop", "desktop", "raw"}:
        resolved_profile = str(meta["device_profile"])
    else:
        resolved_profile = detect_device_profile(run, device_profile)

    is_synth = str(meta.get("data_origin", "")) == "SYNTHETIC_2RC_POC" or str(meta.get("power_source", "")) == "synthetic"
    if resolved_profile != "raw" and not is_synth:
        temp, _ = suppress_idle_single_core_spikes(run)
    else:
        temp = np.asarray(run.temp_pkg_c, dtype=np.float64)

    pwr = np.asarray(run.power_w, dtype=np.float64)
    n = len(temp)

    t0 = _safe_nan_stat(temp[: min(30, n)], np.median, 40.0)
    p0 = _safe_nan_stat(pwr[: min(30, n)], np.median, 10.0)
    p_med_p3 = _safe_nan_stat(pwr[65 : min(120, n)], np.median, p0 + 25.0)
    dp_sust = max(p_med_p3 - p0, 8.0)

    power_source = str(meta.get("power_source", "sensor"))
    if power_source == "proxy":
        power_regime = "Proxy_Normalized"
        scale_p = float(np.clip(38.0 / max(dp_sust, 20.0), 0.20, 1.55))
    else:
        scale_p = float(np.clip((38.0 / dp_sust) ** 0.38, 0.55, 1.55))
        if dp_sust < 22.0:
            power_regime = "Ultrabook_LowPower"
        elif dp_sust <= 55.0 and resolved_profile != "desktop":
            power_regime = "Mainstream_Laptop"
        else:
            power_regime = "HighPerf_Gaming_Desktop"

    rf = float(feat_res.features.get("R_fast", 0.0))
    rs = float(feat_res.features.get("R_slow", 0.0))
    tau_s = float(feat_res.features.get("tau_slow", 20.0))
    dt_core_norm = float(feat_res.features.get("dT_core_norm", 0.0))
    s_z3s = float(feat_res.features.get("S_Z3s", 0.0))
    r_clk = float(feat_res.features.get("R_clock", 0.9))

    phi_fast = float(rf / max(rf + rs, 1e-6))

    p3_tail = temp[95 : min(122, n)]
    t_peak = _safe_nan_stat(p3_tail, lambda v: np.percentile(v, 90.0), _safe_nan_stat(temp, np.max, t0 + 15.0))
    p4_tail = temp[168 : min(180, n)]
    t_end = _safe_nan_stat(p4_tail, np.median, t_peak)
    eta_cool = float(np.clip((t_peak - t_end) / max(t_peak - t0, 1.0), 0.0, 1.0))

    # Apply local hybrid P/E-core active-cluster skew and non-thermal PL2->PL1 guard when called on raw unnormalized runs
    if meta.get("device_profile") is None and resolved_profile != "raw" and not is_synth:
        dP_arr = np.maximum(pwr - p0, 0.0)
        if run.temp_cores_c is not None and run.temp_cores_c.ndim == 2 and run.temp_cores_c.shape[1] >= 10 and n >= 120:
            c_win = np.asarray(run.temp_cores_c[70:120, :], dtype=np.float64)
            valid_r = np.sum(np.isfinite(c_win), axis=1) >= 4
            dp_load = _safe_nan_stat(dP_arr[70:120], np.median, 0.0)
            if np.any(valid_r) and dp_load > 1.0:
                spread = np.nanpercentile(c_win[valid_r], 95.0, axis=1) - np.nanpercentile(c_win[valid_r], 40.0, axis=1)
                dt_core_norm = max(0.0, float(np.median(spread) / dp_load))
        if n >= 120 and t_peak < 82.0:
            dp_burst = _safe_nan_stat(dP_arr[60:70], np.max, 0.0)
            dp_pl1 = _safe_nan_stat(dP_arr[75:120], np.median, 0.0)
            if dp_pl1 > 1.0 and dp_burst > 1.15 * dp_pl1:
                c_pl1 = _safe_nan_stat(run.clock_mhz[72:84], np.max, 0.0)
                c_late = _safe_nan_stat(run.clock_mhz[100:120], np.median, 0.0)
                if c_pl1 > 1e-6:
                    r_clk = float(min(1.0, c_late / (c_pl1 + 1e-9)))

    amb_raw = run.metadata.get("ambient_temp_c")
    t_amb = float(amb_raw) if (amb_raw is not None and np.isfinite(float(amb_raw))) else 26.0
    thermal_headroom = float(np.clip(100.0 * (95.0 - t_peak) / max(95.0 - t_amb, 10.0), 0.0, 100.0))

    rf_crit = 0.50 * scale_p
    rs_crit = 0.68 * scale_p
    skew_crit = 0.11 * scale_p
    sz_crit = 0.135 * scale_p

    tim_burden = (
        0.55 * (rf / max(rf_crit, 1e-6))
        + 0.25 * (max(s_z3s, 0.0) / max(sz_crit, 1e-6))
        + 0.20 * (max(dt_core_norm, 0.0) / max(skew_crit, 1e-6))
    )
    air_burden = (
        0.45 * (rs / max(rs_crit, 1e-6))
        + 0.30 * max(0.0, (tau_s - 14.0) / 22.0)
        + 0.12 * max(0.0, (0.82 - eta_cool) / 0.20)
        + 0.13 * max(0.0, (0.93 - r_clk) / 0.12)
    )

    tim_score = float(np.clip(100.0 * (1.40 - 0.80 * tim_burden), 0.0, 100.0))
    air_score = float(np.clip(100.0 * (1.40 - 0.80 * air_burden), 0.0, 100.0))
    composite = 0.5 * tim_score + 0.5 * air_score

    tim_ok = tim_score >= 60.0
    air_ok = air_score >= 60.0
    if tim_ok and air_ok:
        verdict = "Optimal"
        summary = (
            f"Konduksi TIM (skor mandiri {tim_score:.1f}%) dan pelepasan airflow "
            f"(skor {air_score:.1f}%, pemulihan 30s={eta_cool * 100:.1f}%) berada dalam envelope sehat "
            f"untuk kelas daya {power_regime} (dP={dp_sust:.1f}W)."
        )
    elif tim_ok and not air_ok:
        verdict = "Airflow_Bottleneck"
        summary = (
            f"Konduksi TIM baik ({tim_score:.1f}%), tetapi pembuangan panas heatsink/airflow terhambat "
            f"(skor {air_score:.1f}%, tau_slow={tau_s:.1f}s, cooldown={eta_cool * 100:.1f}%). Bersihkan kipas/sirip radiator."
        )
    elif not tim_ok and air_ok:
        verdict = "TIM_Degraded"
        summary = (
            f"Airflow heatsink sehat ({air_score:.1f}%), tetapi impedansi cepat die-to-TIM melonjak "
            f"(skor {tim_score:.1f}%, R_fast={rf:.3f} C/W pada dP={dp_sust:.1f}W). Disarankan repaste CPU."
        )
    else:
        verdict = "Compound_Critical"
        summary = (
            f"Degradasi ganda pada TIM ({tim_score:.1f}%) dan jalur airflow ({air_score:.1f}%). "
            "Lakukan pembersihan menyeluruh heatsink/fan sekaligus penggantian pasta termal."
        )

    return IntrinsicBenchmarkResult(
        verdict=verdict,
        tim_health_self=round(tim_score, 2),
        airflow_health_self=round(air_score, 2),
        composite_efficiency=round(composite, 2),
        power_regime=power_regime,
        sustained_delta_power_w=round(dp_sust, 2),
        convective_scale_factor=round(scale_p, 4),
        modal_partition_phi=round(phi_fast, 4),
        cooldown_efficiency_eta=round(eta_cool, 4),
        thermal_headroom_pct=round(thermal_headroom, 2),
        clock_retention=round(r_clk, 4),
        summary=summary,
        device_profile=resolved_profile,
    )


def compare_multi_device_runs(
    records: list[tuple[str, TelemetryRun, FeatureResult]],
) -> dict[str, Any]:
    """Compare two or more heterogeneous laptops/PCs on TDP-normalized physical efficiency."""
    if len(records) < 2:
        raise ValueError("Minimal 2 perangkat/file CSV diperlukan untuk perbandingan antar-device.")

    rows: list[dict[str, Any]] = []
    for label_id, run, feat in records:
        sb = run_intrinsic_self_benchmark(run, feat)
        temp = np.asarray(run.temp_pkg_c, dtype=np.float64)
        t_peak = _safe_nan_stat(temp, np.max, 0.0)
        rows.append(
            {
                "device_id": str(label_id),
                "cpu_model": str(run.metadata.get("cpu_model", "Unknown CPU")),
                "device_profile": sb.device_profile,
                "power_source": str(run.metadata.get("power_source", "sensor")),
                "power_regime": sb.power_regime,
                "sustained_delta_power_w": sb.sustained_delta_power_w,
                "t_peak_c": round(t_peak, 2),
                "R_fast": round(float(feat.features["R_fast"]), 4),
                "R_slow": round(float(feat.features["R_slow"]), 4),
                "tau_slow": round(float(feat.features["tau_slow"]), 2),
                "R_clock": round(float(feat.features["R_clock"]), 4),
                "cooldown_efficiency_eta": sb.cooldown_efficiency_eta,
                "modal_partition_phi": sb.modal_partition_phi,
                "thermal_headroom_pct": sb.thermal_headroom_pct,
                "tim_health_self": sb.tim_health_self,
                "airflow_health_self": sb.airflow_health_self,
                "composite_efficiency": sb.composite_efficiency,
                "verdict": sb.verdict,
                "self_benchmark": asdict(sb),
            }
        )

    rows.sort(key=lambda r: r["composite_efficiency"], reverse=True)
    for rank_idx, row in enumerate(rows, start=1):
        row["rank"] = rank_idx

    best = rows[0]
    worst = rows[-1]
    return {
        "n_devices": len(rows),
        "best_overall_device": best["device_id"],
        "lowest_efficiency_device": worst["device_id"],
        "devices": rows,
        "methodology_note": (
            "Perbandingan dilakukan pada skor fisik ternormalisasi daya (Foster 2-RC R_fast/R_slow "
            "dengan penskalaan konvektif s_P = (38 / dP_sust)^0.38 dan rasio pemulihan 30 detik), "
            "bukan suhu mentah °C, sehingga adil membandingkan Ultrabook 15W, Laptop Gaming 65W, hingga PC Desktop 125W."
        ),
    }
