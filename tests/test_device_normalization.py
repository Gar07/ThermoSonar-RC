"""Automated tests for Desktop PC, Hybrid Multi-Core CPU & 1 Hz LHM Sensor Normalization (v2.2.0)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.device_normalization import (
    DESKTOP_2RC_REFERENCE_TAG,
    build_calibrated_desktop_engine,
    detect_device_profile,
    evaluate_effective_baseline_lock,
    normalize_run_and_extract_features,
)
from src.features import simulate_2rc_response
from src.probe import DT_S, N_SAMPLES, TelemetryRun
from src.real_runner import assess_measurement_quality, execute_real_world_test, save_telemetry_csv
from src.self_benchmark import run_intrinsic_self_benchmark


def _make_hybrid_desktop_1hz_run(
    *,
    r_fast: float,
    r_slow: float,
    tau_slow: float,
    p_core_skew_c: float,
    clk_late_ratio: float,
    passive_cooling_drift_c: float = 3.5,
    inject_idle_spikes: bool = True,
    cpu_model: str = "12th Gen Intel(R) Core(TM) i7-12700",
    laptop_id: str = "DESKTOP_PC_TEST",
) -> TelemetryRun:
    """Synthesize a realistic 12-core Hybrid Desktop PC capture with 1 Hz LHM RAPL lag & PL2->PL1 boost."""
    time_s = np.arange(N_SAMPLES, dtype=np.float64) * DT_S
    load = np.full(N_SAMPLES, 1.5, dtype=np.float64)
    load[30:40] = 96.0
    load[60:120] = 96.0

    # True electrical power with 2s PL2 burst (92 W) -> sustained PL1 (73 W)
    p_true = np.full(N_SAMPLES, 9.6, dtype=np.float64)
    p_true[30:34] = 92.0
    p_true[34:40] = 73.0
    p_true[60:64] = 92.0
    p_true[64:120] = 73.0

    dT = simulate_2rc_response(
        np.maximum(p_true - 9.6, 0.0),
        R_fast=r_fast,
        R_slow=r_slow,
        tau_fast=0.8,
        tau_slow=tau_slow,
        dt_s=DT_S,
    )
    drift = passive_cooling_drift_c * np.maximum(0.0, 1.0 - time_s / 14.5)
    t_pkg = np.round(48.5 + drift + dT)

    # 12 hybrid cores: 4 cooler E-cores (-6 C under load) + 8 P-cores with controllable spatial skew
    e_cores = np.repeat(t_pkg[:, None] - (6.0 * (load[:, None] > 50.0)), 4, axis=1)
    p_offsets = np.linspace(-p_core_skew_c, 0.0, 8)[None, :] * (load[:, None] > 50.0)
    p_cores = t_pkg[:, None] + p_offsets
    cores = np.hstack([e_cores, p_cores])

    if inject_idle_spikes:
        # Simulate isolated single-core Windows background interrupts during idle phases
        for idx in (53, 54, 55, 179):
            cores[idx, 10] += 19.0
            t_pkg[idx] = float(np.max(cores[idx]))
            load[idx] = 4.2

    # Simulate LibreHardwareMonitor 1 Hz RAPL boxcar integration + 1.0s lag
    p_lag = np.concatenate([[9.6, 9.6], p_true[:-2]])
    p_lhm = p_lag.copy()
    for s_i in (30, 40, 60, 120):
        # 50/50 energy straddle across 1-second LHM update tick
        p_lhm[s_i + 2 : s_i + 4] = 0.5 * (p_true[s_i - 1] + p_true[s_i + 1])
    p_lhm[1::2] = p_lhm[0::2]

    clk = np.full(N_SAMPLES, 1300.0, dtype=np.float64)
    clk[30:34] = 3320.0
    clk[34:40] = 3000.0
    clk[60:64] = 3320.0
    clk[64:72] = 3015.0
    clk[72:120] = np.linspace(3015.0, 3015.0 * clk_late_ratio, 48)

    raw_sigma = float(np.std(t_pkg[:30], ddof=0))
    return TelemetryRun(
        time_s=time_s,
        temp_pkg_c=t_pkg,
        temp_cores_c=cores,
        clock_mhz=clk,
        power_w=p_lhm,
        cpu_load_pct=load,
        metadata={
            "laptop_id": laptop_id,
            "cpu_model": cpu_model,
            "ambient_temp_c": 26.0,
            "surface_confirmed": True,
            "power_source": "sensor",
            "baseline_sigma_c": raw_sigma,
            "baseline_locked": bool(raw_sigma < 0.5),
            "data_origin": "REAL_FIELD_MEASURED",
        },
    )


def test_detect_device_profile_desktop_vs_laptop_and_overrides() -> None:
    assert detect_device_profile({"cpu_model": "12th Gen Intel(R) Core(TM) i7-12700", "logical_cores": 20}) == "desktop"
    assert detect_device_profile({"cpu_model": "Intel Core i5-12400", "logical_cores": 12}) == "desktop"
    assert detect_device_profile({"cpu_model": "AMD Ryzen 9 7900X 12-Core Processor", "logical_cores": 24}) == "desktop"

    assert detect_device_profile({"cpu_model": "12th Gen Intel(R) Core(TM) i7-12700H", "logical_cores": 20}) == "laptop"
    assert detect_device_profile({"cpu_model": "13th Gen Intel(R) Core(TM) i7-1360P", "logical_cores": 16}) == "laptop"
    assert detect_device_profile({"cpu_model": "AMD Ryzen 7 7840HS w/ Radeon 780M Graphics", "logical_cores": 16}) == "laptop"
    assert detect_device_profile({"cpu_model": "Intel Core i5-1335U", "logical_cores": 12}) == "laptop"

    # Explicit overrides
    assert detect_device_profile({"cpu_model": "Intel Core i7-12700"}, requested="laptop") == "laptop"
    assert detect_device_profile({"cpu_model": "Intel Core i5-1335U"}, requested="desktop") == "desktop"
    assert detect_device_profile({"cpu_model": "Intel Core i7-12700"}, requested="raw") == "raw"

    with pytest.raises(ValueError):
        detect_device_profile({"cpu_model": "Intel Core i7-12700"}, requested="invalid_profile")


def test_detrended_baseline_lock_allows_passive_drift_and_rejects_noise_and_spikes() -> None:
    time_s = np.arange(N_SAMPLES, dtype=np.float64) * DT_S

    # 1. Smooth passive cooling 52 -> 48 C quantized to 1 C integers (raw sigma > 0.5, detrended < 0.5)
    t_drift = np.full(N_SAMPLES, 48.0, dtype=np.float64)
    t_drift[:30] = np.round(np.linspace(52.0, 48.0, 30))
    run_drift = TelemetryRun(
        time_s=time_s,
        temp_pkg_c=t_drift,
        temp_cores_c=None,
        clock_mhz=np.full(N_SAMPLES, 2000.0),
        power_w=np.full(N_SAMPLES, 10.0),
        cpu_load_pct=np.full(N_SAMPLES, 2.0),
        metadata={"baseline_sigma_c": float(np.std(t_drift[:30])), "baseline_locked": False},
    )
    eff_ok, raw_sig, det_sig, slope, used_det = evaluate_effective_baseline_lock(run_drift)
    assert raw_sig >= 0.5
    assert det_sig < 0.5
    assert slope < 0.0
    assert eff_ok is True
    assert used_det is True

    # 2. Alternating noisy idle (+/- 1.2 C) MUST still be rejected
    t_noisy = np.full(N_SAMPLES, 45.0, dtype=np.float64)
    t_noisy[:30] = 45.0 + np.array([-1.2, 1.2] * 15)
    run_noisy = TelemetryRun(
        time_s=time_s,
        temp_pkg_c=t_noisy,
        temp_cores_c=None,
        clock_mhz=np.full(N_SAMPLES, 2000.0),
        power_w=np.full(N_SAMPLES, 10.0),
        cpu_load_pct=np.full(N_SAMPLES, 2.0),
        metadata={"baseline_sigma_c": float(np.std(t_noisy[:30])), "baseline_locked": False},
    )
    eff_noisy, _, det_noisy, _, _ = evaluate_effective_baseline_lock(run_noisy)
    assert eff_noisy is False
    assert det_noisy >= 0.5

    # 3. Single thermal spike during Phase 0 MUST still be rejected
    t_spike = np.full(N_SAMPLES, 45.0, dtype=np.float64)
    t_spike[14] = 58.0
    run_spike = TelemetryRun(
        time_s=time_s,
        temp_pkg_c=t_spike,
        temp_cores_c=None,
        clock_mhz=np.full(N_SAMPLES, 2000.0),
        power_w=np.full(N_SAMPLES, 10.0),
        cpu_load_pct=np.full(N_SAMPLES, 2.0),
        metadata={"baseline_sigma_c": float(np.std(t_spike[:30])), "baseline_locked": False},
    )
    eff_spike, _, _, _, _ = evaluate_effective_baseline_lock(run_spike)
    assert eff_spike is False


def test_desktop_normalization_all_four_classes_and_ood_guard() -> None:
    desk_eng = build_calibrated_desktop_engine(seed=42)

    scenarios = [
        ("Optimal", dict(r_fast=0.22, r_slow=0.15, tau_slow=12.0, p_core_skew_c=2.2, clk_late_ratio=0.97)),
        ("TIM_Degraded", dict(r_fast=0.76, r_slow=0.17, tau_slow=14.5, p_core_skew_c=11.5, clk_late_ratio=0.90)),
        ("Airflow_Bottleneck", dict(r_fast=0.23, r_slow=0.56, tau_slow=38.0, p_core_skew_c=2.8, clk_late_ratio=0.76)),
        ("Compound_Critical", dict(r_fast=0.84, r_slow=0.60, tau_slow=42.0, p_core_skew_c=13.0, clk_late_ratio=0.66)),
    ]

    for expected_cls, params in scenarios:
        raw_run = _make_hybrid_desktop_1hz_run(**params)
        norm_run, feat, summary = normalize_run_and_extract_features(raw_run, device_profile="auto")
        diag = desk_eng.diagnose(feat.vector)
        sb = run_intrinsic_self_benchmark(norm_run, feat, device_profile=summary.resolved_profile)
        qual = assess_measurement_quality(norm_run, feat, diag, self_bench=sb, norm_summary=summary)

        assert summary.resolved_profile == "desktop"
        assert summary.idle_spikes_suppressed >= 3
        assert summary.rapl_lag_samples < 0
        assert summary.effective_baseline_locked is True
        assert summary.normalized_fit_rmse_c < summary.raw_fit_rmse_c
        assert summary.normalized_fit_rmse_c < 2.0
        assert diag.predicted_class == expected_cls, f"Expected {expected_cls}, got {diag.predicted_class} ({diag.status})"
        assert diag.quadrant_label == expected_cls
        if expected_cls == "Optimal":
            assert diag.status == "CERTAIN"
            assert qual["grade"] == "VALID"
            assert sb.verdict == "Optimal"
            assert sb.tim_health_self >= 85.0
            assert sb.airflow_health_self >= 95.0

    # Extreme corrupted/OOD feature vector must still trigger OOD_ALERT on Desktop engine
    ood_diag = desk_eng.diagnose(np.array([15.0, 15.0, 88.0, 4.0, 0.05, 9.0, 0.10], dtype=np.float64))
    assert ood_diag.z_max > 4.0
    assert ood_diag.status == "OOD_ALERT"


def test_execute_real_world_test_and_compiled_exe_desktop_csv_valid(tmp_path: Path) -> None:
    raw_pc_run = _make_hybrid_desktop_1hz_run(
        r_fast=0.22,
        r_slow=0.15,
        tau_slow=12.0,
        p_core_skew_c=2.2,
        clk_late_ratio=0.97,
        laptop_id="GPMPasca_Test",
    )
    csv_in = save_telemetry_csv(raw_pc_run, tmp_path / "desktop_1hz_pc.csv")

    res = execute_real_world_test(
        source="csv",
        csv_path=csv_in,
        laptop_id="GPMPasca_Test",
        cpu_model="12th Gen Intel(R) Core(TM) i7-12700",
        ambient_temp_c=26.0,
        clock_base_mhz=2100.0,
        surface_confirmed=True,
        data_dir=tmp_path / "data_real",
        out_dir=tmp_path / "out_real",
        device_profile="auto",
    )
    assert res["device_profile"] == "desktop"
    assert res["model_source"] == DESKTOP_2RC_REFERENCE_TAG
    assert res["effective_baseline_locked"] is True
    assert res["fit_rmse_c"] < 2.0
    assert res["status"] == "CERTAIN"
    assert res["predicted_class"] == "Optimal"
    assert res["effective_diagnosis"] == "Optimal"
    assert res["measurement_quality"]["grade"] == "VALID"
    assert "SYNTHETIC_2RC_POC" not in (tmp_path / "out_real" / "real_features.csv").read_text(encoding="utf-8")
    assert "SYNTHETIC_2RC_POC" not in (tmp_path / "out_real" / "real_summary.json").read_text(encoding="utf-8")

    html_txt = Path(res["html_report"]).read_text(encoding="utf-8")
    assert "DESKTOP" in html_txt
    assert "INVALID / RETEST REQUIRED" not in html_txt

    # Verify compiled executable with --device-profile auto
    exe_path = PROJECT_ROOT / "dist" / "ThermoSonar-RC" / "ThermoSonar-RC.exe"
    assert exe_path.is_file(), f"Compiled executable missing at {exe_path}"
    proc = subprocess.run(
        [
            str(exe_path),
            "--mode",
            "csv",
            "--csv",
            str(csv_in),
            "--laptop-id",
            "GPMPasca_EXE",
            "--cpu-model",
            "12th Gen Intel(R) Core(TM) i7-12700",
            "--clock-base",
            "2100",
            "--ambient",
            "26",
            "--device-profile",
            "auto",
            "--data-dir",
            str(tmp_path / "exe_data"),
            "--out-dir",
            str(tmp_path / "exe_out"),
            "--no-browser",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["device_profile"] == "desktop"
    assert payload["measurement_quality"]["grade"] == "VALID"
    assert payload["status"] == "CERTAIN"
    assert payload["predicted_class"] == "Optimal"
    assert payload["fit_rmse_c"] < 2.0
