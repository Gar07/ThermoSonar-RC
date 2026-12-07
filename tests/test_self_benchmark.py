"""Unit & integration tests for Standalone Self-Benchmarking, Cross-Device Comparison, and Bundled LHM."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import extract_features, simulate_2rc_response
from src.lhm_manager import DEFAULT_LHM_ZIP_NAME, ensure_lhm_extracted_and_configured, has_bundled_lhm
from src.models import generate_synthetic_poc_dataset
from src.probe import DT_S, N_SAMPLES, TelemetryRun, compute_power_proxy
from src.real_runner import execute_multi_device_comparison, save_telemetry_csv
from src.self_benchmark import compare_multi_device_runs, run_intrinsic_self_benchmark


def _make_device_run(
    *,
    laptop_id: str,
    cpu_model: str,
    r_fast: float,
    r_slow: float,
    tau_slow: float,
    p_idle: float,
    p_load: float,
    skew_c: float,
    clk_drop: float = 0.05,
    proxy_mode: bool = False,
) -> TelemetryRun:
    time_s = np.arange(N_SAMPLES, dtype=np.float64) * DT_S
    load = np.full(N_SAMPLES, 4.0, dtype=np.float64)
    load[30:40] = 100.0
    load[60:120] = 100.0

    power_true = np.full(N_SAMPLES, p_idle, dtype=np.float64)
    power_true[30:40] = p_load
    power_true[60:120] = p_load

    dT = simulate_2rc_response(
        np.maximum(power_true - p_idle, 0.0),
        R_fast=r_fast,
        R_slow=r_slow,
        tau_fast=1.6,
        tau_slow=tau_slow,
        dt_s=DT_S,
    )
    temp_pkg = 40.0 + dT
    temp_cores = np.tile(temp_pkg[:, None], (1, 4))
    for sl in (slice(30, 40), slice(60, 120)):
        temp_cores[sl, 0] += 0.5 * skew_c
        temp_cores[sl, -1] -= 0.5 * skew_c

    clk = np.full(N_SAMPLES, 2200.0, dtype=np.float64)
    clk[30:40] = 3600.0
    clk[60:120] = np.linspace(3600.0, 3600.0 * (1.0 - clk_drop), 60)

    if proxy_mode:
        power_out = compute_power_proxy(load, clk, clock_base_mhz=2400.0)
        p_src = "proxy"
    else:
        power_out = power_true
        p_src = "sensor"

    return TelemetryRun(
        time_s=time_s,
        temp_pkg_c=temp_pkg,
        temp_cores_c=temp_cores,
        clock_mhz=clk,
        power_w=power_out,
        cpu_load_pct=load,
        metadata={
            "laptop_id": laptop_id,
            "cpu_model": cpu_model,
            "ambient_temp_c": 26.0,
            "power_source": p_src,
        },
    )


def test_intrinsic_self_benchmark_zero_dataset_accuracy_and_proxy() -> None:
    runs, _, y, _ = generate_synthetic_poc_dataset(n_per_class_per_laptop=8, seed=42)
    preds = [run_intrinsic_self_benchmark(r, extract_features(r)).verdict for r in runs]
    acc = float(np.mean(np.array(preds) == y))
    assert acc >= 0.95, f"Expected >=95% zero-dataset self-benchmark accuracy, got {acc:.3f}"

    # Verify proxy-power mode (laptops without RAPL/MSR Watt sensor)
    proxy_opt = _make_device_run(
        laptop_id="PROXY_LAP",
        cpu_model="Low-Power Mobile CPU",
        r_fast=0.22,
        r_slow=0.35,
        tau_slow=18.0,
        p_idle=6.0,
        p_load=38.0,
        skew_c=1.2,
        proxy_mode=True,
    )
    sb_proxy = run_intrinsic_self_benchmark(proxy_opt, extract_features(proxy_opt))
    assert sb_proxy.power_regime == "Proxy_Normalized"
    assert sb_proxy.verdict == "Optimal"
    assert sb_proxy.tim_health_self >= 60.0
    assert sb_proxy.airflow_health_self >= 60.0


def test_cross_device_comparison_across_tdp_classes(tmp_path: Path) -> None:
    # Compare 15W healthy Ultrabook, 75W healthy Desktop, and 45W TIM-degraded Gaming laptop
    ultra_ok = _make_device_run(
        laptop_id="Ultra15W_OK",
        cpu_model="i5-1335U",
        r_fast=0.24,
        r_slow=0.45,
        tau_slow=20.0,
        p_idle=5.0,
        p_load=20.0,
        skew_c=0.9,
    )
    desk_ok = _make_device_run(
        laptop_id="Desktop75W_OK",
        cpu_model="i7-12700",
        r_fast=0.22,
        r_slow=0.24,
        tau_slow=22.0,
        p_idle=12.0,
        p_load=82.0,
        skew_c=2.5,
    )
    gaming_bad = _make_device_run(
        laptop_id="Gaming45W_DryTIM",
        cpu_model="i7-12700H",
        r_fast=0.95,
        r_slow=0.35,
        tau_slow=22.0,
        p_idle=10.0,
        p_load=55.0,
        skew_c=11.0,
    )

    p1 = save_telemetry_csv(ultra_ok, tmp_path / "ultra15w.csv")
    p2 = save_telemetry_csv(desk_ok, tmp_path / "desktop75w.csv")
    p3 = save_telemetry_csv(gaming_bad, tmp_path / "gaming_drytim.csv")

    out_html = tmp_path / "comparison.html"
    comp = execute_multi_device_comparison(
        [p1, p2, p3],
        labels=["Ultra15W_OK", "Desktop75W_OK", "Gaming45W_DryTIM"],
        out_html=out_html,
    )
    assert comp["n_devices"] == 3
    assert comp["lowest_efficiency_device"] == "Gaming45W_DryTIM"
    verdicts = {d["device_id"]: d["verdict"] for d in comp["devices"]}
    assert verdicts["Ultra15W_OK"] == "Optimal"
    assert verdicts["Desktop75W_OK"] == "Optimal"
    assert verdicts["Gaming45W_DryTIM"] == "TIM_Degraded"
    assert out_html.is_file()
    html_txt = out_html.read_text(encoding="utf-8")
    assert "Cross-Device" in html_txt
    assert "Desktop75W_OK" in html_txt


def test_bundled_lhm_extraction_and_port8085_config(tmp_path: Path) -> None:
    assert has_bundled_lhm(PROJECT_ROOT) is True

    # Copy bundled zip into isolated tmp workspace to test extraction & config writing cleanly
    src_zip = PROJECT_ROOT / "vendor" / "LibreHardwareMonitor" / DEFAULT_LHM_ZIP_NAME
    dst_vdir = tmp_path / "vendor" / "LibreHardwareMonitor"
    dst_vdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_zip, dst_vdir / DEFAULT_LHM_ZIP_NAME)

    info = ensure_lhm_extracted_and_configured(tmp_path, port=8085)
    assert info["bundled_zip_found"] is True
    assert info["exe_ready"] is True
    assert Path(info["exe_path"]).is_file()
    cfg_path = Path(info["config_path"])
    assert cfg_path.is_file()

    root = ET.parse(cfg_path).getroot()
    settings = {el.attrib["key"]: el.attrib["value"] for el in root.findall("./appSettings/add")}
    assert settings["runWebServerMenuItem"] == "true"
    assert settings["listenerPort"] == "8085"
    assert settings["authenticationEnabled"] == "false"


def test_compiled_exe_compare_mode_and_bundled_lhm(tmp_path: Path) -> None:
    exe_path = PROJECT_ROOT / "dist" / "ThermoSonar-RC" / "ThermoSonar-RC.exe"
    assert exe_path.is_file()

    p1 = save_telemetry_csv(
        _make_device_run(
            laptop_id="DEV_A",
            cpu_model="CPU_A",
            r_fast=0.22,
            r_slow=0.30,
            tau_slow=19.0,
            p_idle=8.0,
            p_load=48.0,
            skew_c=1.2,
        ),
        tmp_path / "dev_a.csv",
    )
    p2 = save_telemetry_csv(
        _make_device_run(
            laptop_id="DEV_B",
            cpu_model="CPU_B",
            r_fast=0.25,
            r_slow=1.05,
            tau_slow=55.0,
            p_idle=8.0,
            p_load=48.0,
            skew_c=1.5,
            clk_drop=0.26,
        ),
        tmp_path / "dev_b.csv",
    )
    out_html = tmp_path / "exe_compare.html"
    proc = subprocess.run(
        [
            str(exe_path),
            "--mode",
            "compare",
            "--compare-csvs",
            str(p1),
            str(p2),
            "--out",
            str(out_html),
            "--no-browser",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["n_devices"] == 2
    assert payload["best_overall_device"] == "dev_a"
    assert out_html.is_file()
