"""Automated tests for real-world runner, CLI, and compiled Windows executable."""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import simulate_2rc_response
from src.probe import DT_S, N_SAMPLES, TelemetryRun, load_csv_telemetry, run_dual_pulse_probe
from src.features import extract_features
from src.real_runner import (
    METADATA_COLUMNS,
    append_real_metadata,
    assess_measurement_quality,
    detect_system_info,
    execute_real_world_test,
    execute_repaste_comparison,
    get_diagnostic_engine,
    run_readiness_selfcheck,
    save_telemetry_csv,
)


def _build_sample_run(r_fast: float = 0.24, r_slow: float = 0.42, skew: float = 1.6, laptop_id: str = "REAL_LAPTOP_1") -> TelemetryRun:
    time_s = np.arange(N_SAMPLES, dtype=np.float64) * DT_S
    p_idle = 8.0
    p_load = 46.0
    load = np.full(N_SAMPLES, 4.0, dtype=np.float64)
    load[30:40] = 100.0
    load[60:120] = 100.0

    power_w = np.full(N_SAMPLES, p_idle, dtype=np.float64)
    power_w[30:40] = p_load
    power_w[60:120] = p_load

    dT = simulate_2rc_response(
        np.maximum(power_w - p_idle, 0.0),
        R_fast=r_fast,
        R_slow=r_slow,
        tau_fast=1.8,
        tau_slow=26.0,
        dt_s=DT_S,
    )
    temp_pkg = 41.0 + dT
    temp_cores = np.tile(temp_pkg[:, None], (1, 4))
    temp_cores[30:40, 0] += 0.5 * skew
    temp_cores[30:40, -1] -= 0.5 * skew
    temp_cores[60:120, 0] += 0.5 * skew
    temp_cores[60:120, -1] -= 0.5 * skew

    clock = np.full(N_SAMPLES, 2400.0, dtype=np.float64)
    clock[30:40] = 3900.0
    clock[60:120] = 3600.0

    return TelemetryRun(
        time_s=time_s,
        temp_pkg_c=temp_pkg,
        temp_cores_c=temp_cores,
        clock_mhz=clock,
        power_w=power_w,
        cpu_load_pct=load,
        metadata={"laptop_id": laptop_id, "cpu_model": "Test CPU", "power_source": "sensor"},
    )


def test_detect_system_info_and_csv_roundtrip(tmp_path: Path) -> None:
    info = detect_system_info()
    assert info["laptop_id"]
    assert info["cpu_model"]
    assert info["logical_cores"] >= 1
    assert info["clock_base_mhz"] > 0.0

    run = _build_sample_run()
    csv_path = save_telemetry_csv(run, tmp_path / "roundtrip.csv")
    loaded = load_csv_telemetry(csv_path)
    assert loaded.time_s.shape == (N_SAMPLES,)
    assert np.allclose(loaded.temp_pkg_c, run.temp_pkg_c, atol=1e-2)
    assert np.allclose(loaded.power_w, run.power_w, atol=1e-2)


def test_append_real_metadata_matches_template_schema(tmp_path: Path) -> None:
    tmpl = PROJECT_ROOT / "data" / "real" / "metadata_template.csv"
    with tmpl.open("r", encoding="utf-8") as f:
        tmpl_cols = tuple(next(csv.reader(f)))
    assert tmpl_cols == METADATA_COLUMNS

    meta = append_real_metadata(
        tmp_path / "metadata.csv",
        {
            "laptop_id": "LAP_01",
            "cpu_model": "i7-1360P",
            "label": "Optimal",
            "surface_confirmed": True,
            "ambient_temp_c": 26.0,
            "clock_base_mhz": 2400.0,
            "csv_path": "runs/lap01.csv",
        },
    )
    with meta.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == METADATA_COLUMNS
    assert len(rows) == 2


def test_probe_progress_callback_and_cancel_hook() -> None:
    seen_k: list[int] = []
    cancel_ev = threading.Event()

    def _cb(k: int, phase: str, t_pkg: float, pwr: float | None, clk: float) -> None:
        seen_k.append(k)
        if k >= 9:
            cancel_ev.set()

    run = run_dual_pulse_probe(
        surface_confirmed=True,
        mock_mode=True,
        progress_cb=_cb,
        cancel_event=cancel_ev,
    )
    assert seen_k == list(range(10))
    assert run.metadata["aborted_user_cancel"] is True
    assert run.metadata["valid_samples"] == 10


def test_execute_real_world_test_live_mock_and_csv(tmp_path: Path) -> None:
    data_dir = tmp_path / "data_real"
    out_dir = tmp_path / "out_real"

    res_live = execute_real_world_test(
        source="live",
        laptop_id="TEST_LIVE_01",
        label="Optimal",
        surface_confirmed=True,
        data_dir=data_dir,
        out_dir=out_dir,
        mock_mode=True,
    )
    assert Path(res_live["saved_csv"]).is_file()
    assert Path(res_live["metadata_csv"]).is_file()
    assert Path(res_live["html_report"]).is_file()
    assert (out_dir / "real_features.csv").is_file()
    assert (out_dir / "real_summary.json").is_file()

    # CSV real-world flow
    src_csv = save_telemetry_csv(_build_sample_run(r_fast=0.92, r_slow=0.40, skew=8.5), tmp_path / "tim_sample.csv")
    res_csv = execute_real_world_test(
        source="csv",
        csv_path=src_csv,
        laptop_id="TEST_CSV_02",
        label="TIM_Degraded",
        surface_confirmed=True,
        data_dir=data_dir,
        out_dir=out_dir,
    )
    html_txt = Path(res_csv["html_report"]).read_text(encoding="utf-8")
    assert "REAL_FIELD_MEASURED" in html_txt
    assert "SYNTHETIC_2RC_POC" not in (out_dir / "real_features.csv").read_text(encoding="utf-8")
    assert "SYNTHETIC_2RC_POC" not in (out_dir / "real_summary.json").read_text(encoding="utf-8")


def test_execute_repaste_and_readiness_selfcheck(tmp_path: Path) -> None:
    before_csv = save_telemetry_csv(_build_sample_run(r_fast=0.95, r_slow=0.40, skew=9.0), tmp_path / "before.csv")
    after_csv = save_telemetry_csv(_build_sample_run(r_fast=0.22, r_slow=0.38, skew=1.5), tmp_path / "after.csv")
    rep = execute_repaste_comparison(before_csv, after_csv, out_html=tmp_path / "repaste.html")
    assert rep["delta_R_fast"] < 0.0
    assert rep["delta_tim_health"] > 0.0
    assert rep["improved"] is True
    assert Path(rep["html_report"]).is_file()

    sc = run_readiness_selfcheck(lhm_url="http://127.0.0.1:59999/data.json")
    assert sc["ready"] is True
    assert sc["foster_2rc_r_fast_err_pct"] < 5.0
    assert sc["foster_2rc_r_slow_err_pct"] < 5.0


def test_compiled_windows_executable_selfcheck_and_csv(tmp_path: Path) -> None:
    exe_path = PROJECT_ROOT / "dist" / "ThermoSonar-RC" / "ThermoSonar-RC.exe"
    assert exe_path.is_file(), f"Compiled executable missing at {exe_path}"

    proc_sc = subprocess.run(
        [str(exe_path), "--mode", "selfcheck", "--lhm-url", "http://127.0.0.1:59999/data.json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc_sc.returncode == 0, proc_sc.stderr
    sc_payload = json.loads(proc_sc.stdout)
    assert sc_payload["ready"] is True

    sample_csv = save_telemetry_csv(_build_sample_run(r_fast=0.25, r_slow=0.40), tmp_path / "exe_input.csv")
    proc_csv = subprocess.run(
        [
            str(exe_path),
            "--mode",
            "csv",
            "--csv",
            str(sample_csv),
            "--laptop-id",
            "EXE_TEST",
            "--label",
            "Optimal",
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
    assert proc_csv.returncode == 0, proc_csv.stderr
    csv_payload = json.loads(proc_csv.stdout)
    assert Path(csv_payload["html_report"]).is_file()
    assert (tmp_path / "exe_out" / "real_features.csv").is_file()
    assert (tmp_path / "exe_out" / "real_summary.json").is_file()


def test_burn_worker_is_pure_stdlib_without_ml_imports() -> None:
    code = (
        "import sys; import src._burn_worker; "
        "bad = [m for m in ('numpy','scipy','sklearn','pandas','matplotlib','psutil','requests') if m in sys.modules]; "
        "assert not bad, f'Heavy modules loaded: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_probe_persistent_pool_and_transient_lhm_resilience() -> None:
    run = run_dual_pulse_probe(
        surface_confirmed=True,
        mock_mode=True,
        spawn_workers_in_mock=True,
        n_workers=4,
        dt_sleep_override=0.0,
    )
    assert run.metadata["workers_used"] == 4
    assert run.metadata["valid_samples"] == N_SAMPLES
    assert len(mp.active_children()) == 0

    # Transient LHM outage (<= 2 consecutive missing polls) is tolerated, whereas >3 fails cleanly
    calls = {"n": 0}

    def _flaky_lhm(url: str = "", timeout_s: float = 1.0) -> dict:
        calls["n"] += 1
        idx = calls["n"]
        if idx in (10, 11):
            return {"available": False, "error": "transient timeout"}
        return {
            "available": True,
            "cpu_model": "Test CPU",
            "temp_pkg_c": 42.0 if idx < 35 else 62.0,
            "temp_cores_c": [41.0, 42.0],
            "power_pkg_w": 12.0 if idx < 35 else 45.0,
            "clock_mhz": 3200.0,
            "cpu_load_pct": 10.0 if idx < 35 else 95.0,
        }

    with pytest.MonkeyPatch.context() as mpatch:
        mpatch.setattr("src.probe.fetch_lhm_snapshot", _flaky_lhm)
        res_ok = run_dual_pulse_probe(
            surface_confirmed=True,
            mock_mode=False,
            n_workers=0,
            dt_sleep_override=0.0,
            max_lhm_consecutive_errors=3,
        )
    assert res_ok.metadata["valid_samples"] == N_SAMPLES
    assert any("Transient LHM read timeout" in w for w in res_ok.metadata["warnings"])


def test_measurement_quality_gate_aborted_and_valid() -> None:
    engine, _ = get_diagnostic_engine()
    good_run = _build_sample_run(r_fast=0.22, r_slow=0.45, skew=1.4)
    good_run.metadata.update({"baseline_locked": True, "baseline_sigma_c": 0.15, "aborted_kill_switch": False})
    good_feat = extract_features(good_run)
    good_diag = engine.diagnose(good_feat.vector)
    q_good = assess_measurement_quality(good_run, good_feat, good_diag)
    assert q_good["grade"] == "VALID"
    assert q_good["reliable"] is True

    bad_run = _build_sample_run(r_fast=0.005, r_slow=1.20, skew=4.0)
    bad_run.metadata.update(
        {
            "baseline_locked": False,
            "baseline_sigma_c": 7.84,
            "aborted_kill_switch": True,
            "kill_switch_time_s": 61.5,
        }
    )
    bad_feat = extract_features(bad_run)
    bad_diag = engine.diagnose(bad_feat.vector)
    q_bad = assess_measurement_quality(bad_run, bad_feat, bad_diag)
    assert q_bad["grade"] == "INVALID_RETEST_REQUIRED"
    assert q_bad["reliable"] is False
    assert q_bad["effective_diagnosis"] == "UNRELIABLE_RETEST_REQUIRED"
    assert len(q_bad["reasons"]) >= 2


def test_ood_quality_verdict_uses_physical_quadrant() -> None:
    from dataclasses import replace
    from src.html_report import render_html_report

    engine, _ = get_diagnostic_engine()
    opt_run = _build_sample_run(r_fast=0.25, r_slow=0.25, skew=1.2)
    opt_run.metadata.update({"baseline_locked": True, "baseline_sigma_c": 0.25, "aborted_kill_switch": False})
    opt_feat = extract_features(opt_run)
    shifted_vec = opt_feat.vector.copy()
    shifted_vec[4] = 0.033  # real-world 1Hz LHM + Turbo Boost H_loop domain shift
    shifted_feats = dict(opt_feat.features)
    shifted_feats["H_loop"] = 0.033
    shifted_feat_res = replace(opt_feat, features=shifted_feats, vector=shifted_vec)

    diag = engine.diagnose(shifted_vec)
    assert diag.status == "OOD_ALERT"
    assert diag.quadrant_label == "Optimal"

    quality = assess_measurement_quality(opt_run, shifted_feat_res, diag)
    assert quality["grade"] == "CAUTION"
    assert quality["effective_diagnosis"] == "SELF_BENCHMARK: Optimal (Quadrant: Optimal)"
    assert "OOD_ALERT (Compound_Critical)" not in quality["effective_diagnosis"]
    assert any("H_loop" in r for r in quality["reasons"])

    html_str = render_html_report(opt_run, shifted_feat_res, diag, title_tag="REAL_FIELD_MEASURED")
    assert "Physical Quadrant (Raw SVM:" in html_str
    assert "Optimal" in html_str


def test_compiled_exe_verify_workers_and_clean_cli_errors(tmp_path: Path) -> None:
    exe_path = PROJECT_ROOT / "dist" / "ThermoSonar-RC" / "ThermoSonar-RC.exe"
    assert exe_path.is_file(), f"Compiled executable missing at {exe_path}"

    proc_sc = subprocess.run(
        [
            str(exe_path),
            "--mode",
            "selfcheck",
            "--verify-workers",
            "--lhm-url",
            "http://127.0.0.1:59999/data.json",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc_sc.returncode == 0, proc_sc.stderr
    assert "FutureWarning" not in proc_sc.stderr
    assert "OpenBLAS" not in proc_sc.stderr
    assert "Traceback" not in proc_sc.stderr
    sc_payload = json.loads(proc_sc.stdout)
    assert sc_payload["ready"] is True
    assert sc_payload["worker_spawn_ok"] is True
    assert sc_payload["worker_spawn_count"] >= 1

    # Missing CSV should emit clean Indonesian error without PyInstaller traceback
    proc_bad_csv = subprocess.run(
        [str(exe_path), "--mode", "csv", "--csv", str(tmp_path / "missing_log.csv"), "--no-browser"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc_bad_csv.returncode == 2
    assert "Traceback" not in proc_bad_csv.stderr
    assert "[PYI-" not in proc_bad_csv.stderr
    assert "tidak ditemukan" in proc_bad_csv.stderr.lower()

    proc_bad_rep = subprocess.run(
        [
            str(exe_path),
            "--mode",
            "repaste",
            "--before",
            str(tmp_path / "b.csv"),
            "--after",
            str(tmp_path / "a.csv"),
            "--no-browser",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc_bad_rep.returncode == 2
    assert "Traceback" not in proc_bad_rep.stderr
    assert "[PYI-" not in proc_bad_rep.stderr

