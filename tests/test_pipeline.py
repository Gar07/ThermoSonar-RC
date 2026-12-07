"""Core offline unit & integration test suite for ThermoSonar-RC (Milestone M3 / F12)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diagnose import ThermalDiagnosticEngine
from src.features import FEATURE_NAMES, extract_features, simulate_2rc_response
from src.html_report import render_html_report
from src.models import (
    CLASS_NAMES,
    DATASET_ORIGIN_SYNTHETIC_POC,
    DTW1NN,
    MiniRocketLite,
    StaticPeakBaseline,
    build_track_a_models,
    evaluate_benchmarks,
    generate_synthetic_poc_dataset,
)
from src.probe import (
    DT_S,
    N_SAMPLES,
    PHASES,
    TelemetryRun,
    check_baseline_lock,
    compute_power_proxy,
    run_dual_pulse_probe,
)


def _make_dual_pulse_run(
    r_fast: float = 0.25,
    r_slow: float = 0.40,
    tau_fast: float = 1.6,
    tau_slow: float = 22.0,
    p_load: float = 45.0,
    skew_c: float = 1.5,
    clk_drop: float = 0.03,
    noise_std: float = 0.0,
    seed: int = 0,
    laptop_id: str = "unit_test_laptop",
) -> TelemetryRun:
    rng = np.random.default_rng(seed)
    time_s = np.arange(N_SAMPLES, dtype=np.float64) * DT_S

    p_idle = 8.0
    cpu_load = np.full(N_SAMPLES, 4.0, dtype=np.float64)
    cpu_load[30:40] = 100.0
    cpu_load[60:120] = 100.0

    power_w = np.full(N_SAMPLES, p_idle, dtype=np.float64)
    power_w[30:40] = p_load
    power_w[60:120] = p_load

    dT = simulate_2rc_response(
        np.maximum(power_w - p_idle, 0.0),
        R_fast=r_fast,
        R_slow=r_slow,
        tau_fast=tau_fast,
        tau_slow=tau_slow,
        dt_s=DT_S,
    )
    noise = rng.normal(0.0, noise_std, size=N_SAMPLES) if noise_std > 0 else 0.0
    temp_pkg = 40.0 + dT + noise

    temp_cores = np.tile(temp_pkg[:, None], (1, 4))
    load_mask = cpu_load > 50.0
    temp_cores[load_mask, 0] += 0.5 * skew_c
    temp_cores[load_mask, -1] -= 0.5 * skew_c

    clock_mhz = np.full(N_SAMPLES, 2200.0, dtype=np.float64)
    clock_mhz[30:40] = 4000.0
    clock_mhz[60:120] = np.linspace(4000.0, 4000.0 * (1.0 - clk_drop), 60)

    return TelemetryRun(
        time_s=time_s,
        temp_pkg_c=temp_pkg,
        temp_cores_c=temp_cores,
        clock_mhz=clock_mhz,
        power_w=power_w,
        cpu_load_pct=cpu_load,
        metadata={"laptop_id": laptop_id, "data_origin": DATASET_ORIGIN_SYNTHETIC_POC},
    )


def test_dual_pulse_schedule_guardrails_and_proxy() -> None:
    assert len(PHASES) == 5
    with pytest.raises((ValueError, RuntimeError)):
        run_dual_pulse_probe(surface_confirmed=False, mock_mode=True)

    locked_ok, sigma_ok = check_baseline_lock(np.full(30, 42.0))
    locked_bad, sigma_bad = check_baseline_lock(np.array([40.0, 42.5] * 15))
    assert locked_ok is True and sigma_ok < 0.5
    assert locked_bad is False and sigma_bad >= 0.5

    load = np.array([10.0, 100.0], dtype=np.float64)
    clk = np.array([1200.0, 3600.0], dtype=np.float64)
    proxy = compute_power_proxy(load, clk, clock_base_mhz=2400.0)
    assert proxy[0] == pytest.approx(10.0 * (0.5 ** 2), rel=1e-6)
    assert proxy[1] == pytest.approx(100.0 * (1.5 ** 2), rel=1e-6)


def test_foster_2rc_recovery_and_tdp_invariance() -> None:
    run_15w = _make_dual_pulse_run(r_fast=0.65, r_slow=0.85, tau_fast=2.2, tau_slow=34.0, p_load=23.0, noise_std=0.05, seed=11)
    run_45w = _make_dual_pulse_run(r_fast=0.65, r_slow=0.85, tau_fast=2.2, tau_slow=34.0, p_load=53.0, noise_std=0.05, seed=12)

    res_15 = extract_features(run_15w)
    res_45 = extract_features(run_45w)

    assert abs(res_45.fit.R_fast - 0.65) / 0.65 < 0.08
    assert abs(res_45.fit.R_slow - 0.85) / 0.85 < 0.08
    assert abs(res_45.fit.tau_slow - 34.0) / 34.0 < 0.08
    assert abs(res_15.fit.R_fast - res_45.fit.R_fast) / res_45.fit.R_fast < 0.03
    assert abs(res_15.fit.R_slow - res_45.fit.R_slow) / res_45.fit.R_slow < 0.03


def test_tim_vs_airflow_decoupling_and_hysteresis() -> None:
    opt = extract_features(_make_dual_pulse_run(r_fast=0.22, r_slow=0.36, tau_fast=1.5, tau_slow=18.0, skew_c=1.5))
    air = extract_features(_make_dual_pulse_run(r_fast=0.24, r_slow=1.10, tau_fast=1.6, tau_slow=52.0, skew_c=2.0, clk_drop=0.28))
    tim = extract_features(_make_dual_pulse_run(r_fast=0.95, r_slow=0.38, tau_fast=2.8, tau_slow=21.0, skew_c=9.0, clk_drop=0.10))

    assert tim.features["R_fast"] > 2.5 * opt.features["R_fast"]
    assert tim.features["dT_core_norm"] > 2.5 * opt.features["dT_core_norm"]
    assert tim.features["S_Z3s"] > 2.0 * opt.features["S_Z3s"]
    assert air.features["R_slow"] > 2.0 * opt.features["R_slow"]
    assert air.features["tau_slow"] > 2.0 * opt.features["tau_slow"]
    assert abs(air.features["R_fast"] - opt.features["R_fast"]) < 0.10
    assert opt.features["H_loop"] > 0.0


def test_track_a_and_track_b_benchmarks() -> None:
    runs, x_df, y, laptop_ids = generate_synthetic_poc_dataset(n_per_class_per_laptop=6, seed=42)
    assert all(r.metadata.get("data_origin") == DATASET_ORIGIN_SYNTHETIC_POC for r in runs)

    x_mat = x_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    curves = np.vstack([r.temp_pkg_c - float(np.mean(r.temp_pkg_c[:30])) for r in runs])
    i_tr, i_te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)

    for name, pipe in build_track_a_models(random_state=42).items():
        pipe.fit(x_mat[i_tr], y[i_tr])
        acc = float(np.mean(pipe.predict(x_mat[i_te]) == y[i_te]))
        assert acc >= 0.85, f"{name} accuracy below expected PoC threshold: {acc}"

    for clf in (StaticPeakBaseline(), DTW1NN(), MiniRocketLite(random_state=42)):
        clf.fit(curves[i_tr], y[i_tr])
        preds = clf.predict(curves[i_te])
        assert preds.shape == (len(i_te),)

    bench = evaluate_benchmarks(runs=runs, X_df=x_df, y=y, laptop_ids=laptop_ids, n_splits=5, random_state=42)
    assert bench["dataset_origin"] == DATASET_ORIGIN_SYNTHETIC_POC
    assert bench["real_field_measured"] is False
    assert bench["lolo_cv"]["status"] == "completed"
    assert len(bench["feature_ablation"]) == 1 + 2 * len(FEATURE_NAMES)
    assert "SVM-RBF_vs_StaticPeakBaseline" in bench["wilcoxon_tests"]


def test_conformal_coverage_ood_quadrant_and_fisher() -> None:
    _, x_df, y, _ = generate_synthetic_poc_dataset(n_per_class_per_laptop=10, seed=42)
    x_mat = x_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    idx = np.arange(len(y))
    i_tr_cal, i_te = train_test_split(idx, test_size=0.25, stratify=y, random_state=42)
    i_tr, i_cal = train_test_split(i_tr_cal, test_size=0.33, stratify=y[i_tr_cal], random_state=42)

    engine = ThermalDiagnosticEngine(alpha=0.10, random_state=42)
    engine.fit(x_mat[i_tr], y[i_tr])
    engine.calibrate(x_mat[i_cal], y[i_cal])

    ev = engine.evaluate_conformal(x_mat[i_te], y[i_te])
    assert ev["test_coverage"] >= 0.85

    ood_diag = engine.diagnose(np.array([15.0, 15.0, 85.0, 3.0, 0.99, 8.0, 0.2], dtype=np.float64))
    assert ood_diag.z_max > 4.0
    assert ood_diag.status == "OOD_ALERT"

    opt_diag = engine.diagnose(np.mean(x_mat[y == "Optimal"], axis=0))
    assert set(opt_diag.prediction_set).issubset(set(CLASS_NAMES))
    assert 0.0 <= opt_diag.tim_health_index <= 100.0
    assert 0.0 <= opt_diag.airflow_health_index <= 100.0
    assert sum(v["pct"] for v in opt_diag.fisher_attributions.values()) == pytest.approx(100.0, abs=0.5)


def test_repaste_before_after_comparison() -> None:
    _, x_df, y, _ = generate_synthetic_poc_dataset(n_per_class_per_laptop=8, seed=42)
    x_mat = x_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    i_tr, i_cal = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=42)

    engine = ThermalDiagnosticEngine(alpha=0.10, random_state=42)
    engine.fit(x_mat[i_tr], y[i_tr])
    engine.calibrate(x_mat[i_cal], y[i_cal])

    before = _make_dual_pulse_run(r_fast=0.95, r_slow=0.38, tau_fast=2.8, tau_slow=21.0, skew_c=8.5, clk_drop=0.10, seed=1)
    after = _make_dual_pulse_run(r_fast=0.22, r_slow=0.36, tau_fast=1.5, tau_slow=18.0, skew_c=1.5, clk_drop=0.03, seed=2)
    rep = engine.compare_repaste_pair(before, after)

    assert rep.delta_R_fast < 0.0
    assert rep.delta_S_Z3s < 0.0
    assert rep.delta_tim_health > 0.0
    assert rep.improved is True


def test_html_report_generation(tmp_path: Path) -> None:
    _, x_df, y, _ = generate_synthetic_poc_dataset(n_per_class_per_laptop=6, seed=42)
    x_mat = x_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    i_tr, i_cal = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=42)

    engine = ThermalDiagnosticEngine(alpha=0.10, random_state=42)
    engine.fit(x_mat[i_tr], y[i_tr])
    engine.calibrate(x_mat[i_cal], y[i_cal])

    run = _make_dual_pulse_run(r_fast=0.95, r_slow=0.38, skew_c=8.0)
    feat = extract_features(run)
    diag = engine.diagnose(feat.vector)
    html_str = render_html_report(run, feat, diag, title_tag=DATASET_ORIGIN_SYNTHETIC_POC)
    out_file = tmp_path / "diag_report.html"
    out_file.write_text(html_str, encoding="utf-8")

    assert out_file.is_file()
    assert "data:image/png;base64," in html_str
    assert DATASET_ORIGIN_SYNTHETIC_POC in html_str
