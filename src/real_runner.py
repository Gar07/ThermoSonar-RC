"""Shared real-world automated testing, telemetry export, and evaluation orchestrator.

Used by CLI, Desktop Tkinter GUI (``thermosonar_app.py``), and Streamlit (``app.py``)
so all three frontends share one single-source-of-truth execution pipeline.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
import platform
import re
import socket
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import train_test_split

from .device_normalization import (
    DESKTOP_2RC_REFERENCE_TAG,
    NormalizationSummary,
    build_calibrated_desktop_engine,
    detect_device_profile,
    evaluate_effective_baseline_lock,
    normalize_run_and_extract_features,
)
from .diagnose import DiagnosticReport, RepasteReport, ThermalDiagnosticEngine
from .features import FEATURE_NAMES, FeatureResult, extract_features, simulate_2rc_response
from .html_report import build_calibrated_poc_engine, render_html_report, render_multi_device_html_report
from .lhm_manager import has_bundled_lhm
from .models import CLASS_NAMES
from .self_benchmark import (
    IntrinsicBenchmarkResult,
    compare_multi_device_runs,
    run_intrinsic_self_benchmark,
)
from .probe import (
    DEFAULT_KILL_SWITCH_C,
    DEFAULT_LHM_URL,
    DT_S,
    N_SAMPLES,
    TelemetryRun,
    _resolve_default_workers,
    _start_burn_pool,
    _stop_burn_workers,
    check_baseline_lock,
    fetch_lhm_snapshot,
    load_csv_telemetry,
    run_dual_pulse_probe,
)
from .run_experiments import run_real_experiments

METADATA_COLUMNS: tuple[str, ...] = (
    "laptop_id",
    "cpu_model",
    "label",
    "surface_confirmed",
    "ambient_temp_c",
    "clock_base_mhz",
    "repaste_pair_id",
    "repaste_stage",
    "csv_path",
    "notes",
)


def resolve_workspace_root() -> Path:
    """Resolve data/output root cleanly for both source runs and frozen PyInstaller EXEs."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        # If running from <repo>/dist/ThermoSonar-RC/ThermoSonar-RC.exe, share <repo>/data & outputs
        repo_candidate = exe_dir.parent.parent
        if (repo_candidate / "data" / "real" / "metadata_template.csv").is_file():
            return repo_candidate
        return exe_dir
    return Path(__file__).resolve().parent.parent


def _sanitize_slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("_") or "LAPTOP"


def detect_system_info() -> dict[str, Any]:
    """Auto-detect local Windows/POSIX laptop ID, CPU model, logical cores, and base clock."""
    hostname = socket.gethostname() or "LOCAL_LAPTOP"
    laptop_id = _sanitize_slug(hostname)[:32]
    cpu_model = platform.processor() or "Unknown CPU"

    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name_val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if str(name_val).strip():
                cpu_model = re.sub(r"\s+", " ", str(name_val)).strip()
        except Exception:
            pass

    clock_base_mhz = 2400.0
    try:
        freq = psutil.cpu_freq()
        if freq is not None:
            if freq.max and float(freq.max) > 0:
                clock_base_mhz = float(freq.max)
            elif freq.current and float(freq.current) > 0:
                clock_base_mhz = float(freq.current)
    except Exception:
        pass

    logical_cores = int(psutil.cpu_count(logical=True) or 2)
    info = {
        "laptop_id": laptop_id,
        "cpu_model": cpu_model,
        "logical_cores": logical_cores,
        "clock_base_mhz": round(clock_base_mhz, 1),
    }
    info["device_profile"] = detect_device_profile(info, "auto")
    return info


def save_telemetry_csv(run: TelemetryRun, csv_path: Path) -> Path:
    """Save a canonical 180-sample TelemetryRun to CSV compatible with ``load_csv_telemetry``."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    data: dict[str, Any] = {
        "Time_s": np.asarray(run.time_s, dtype=np.float64),
        "CPU Package [°C]": np.asarray(run.temp_pkg_c, dtype=np.float64),
    }
    if run.temp_cores_c is not None and run.temp_cores_c.ndim == 2:
        for idx in range(run.temp_cores_c.shape[1]):
            data[f"Core #{idx} [°C]"] = np.asarray(run.temp_cores_c[:, idx], dtype=np.float64)

    power_src = str(run.metadata.get("power_source", "sensor"))
    if power_src != "proxy":
        data["CPU Package Power [W]"] = np.asarray(run.power_w, dtype=np.float64)
    data["Core Clocks [MHz]"] = np.asarray(run.clock_mhz, dtype=np.float64)
    data["Total CPU Usage [%]"] = np.asarray(run.cpu_load_pct, dtype=np.float64)

    pd.DataFrame(data).to_csv(csv_path, index=False, float_format="%.4f")
    return csv_path


def append_real_metadata(metadata_csv: Path, row: dict[str, Any]) -> Path:
    """Append one real-world measurement row to ``metadata.csv`` using exact template headers."""
    metadata_csv = Path(metadata_csv)
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = metadata_csv.is_file() and metadata_csv.stat().st_size > 0

    clean_row = {col: ("" if row.get(col) is None else row.get(col)) for col in METADATA_COLUMNS}
    with metadata_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(METADATA_COLUMNS))
        if not file_exists:
            writer.writeheader()
        writer.writerow(clean_row)
    return metadata_csv


def get_diagnostic_engine(
    real_features_csv: Path | None = None,
    seed: int = 42,
    device_profile: str = "laptop",
) -> tuple[ThermalDiagnosticEngine, str]:
    """Load real-trained Split Conformal engine if enough labeled real data exists, else Desktop/Laptop PoC reference."""
    prof = str(device_profile or "laptop").strip().lower()
    if real_features_csv is not None and Path(real_features_csv).is_file():
        try:
            df = pd.read_csv(real_features_csv)
            if set(FEATURE_NAMES).issubset(df.columns) and "label" in df.columns:
                df_lbl = df[df["label"].isin(CLASS_NAMES)].dropna(subset=FEATURE_NAMES)
                if "device_profile" in df_lbl.columns and prof in {"laptop", "desktop"}:
                    df_prof = df_lbl[df_lbl["device_profile"].astype(str).str.lower() == prof]
                    p_counts = df_prof["label"].value_counts()
                    if len(p_counts) >= 2 and int(p_counts.min()) >= 4:
                        df_lbl = df_prof
                counts = df_lbl["label"].value_counts()
                if len(counts) >= 2 and int(counts.min()) >= 4:
                    x_mat = df_lbl[FEATURE_NAMES].to_numpy(dtype=np.float64)
                    y_arr = df_lbl["label"].to_numpy(dtype=str)
                    i_tr, i_cal = train_test_split(
                        np.arange(len(y_arr)),
                        test_size=0.35,
                        stratify=y_arr,
                        random_state=seed,
                    )
                    engine = ThermalDiagnosticEngine(alpha=0.10, random_state=seed)
                    engine.fit(x_mat[i_tr], y_arr[i_tr])
                    engine.calibrate(x_mat[i_cal], y_arr[i_cal])
                    return engine, "REAL_FIELD_TRAINED"
        except Exception:
            pass

    if prof == "desktop":
        return build_calibrated_desktop_engine(seed=seed), DESKTOP_2RC_REFERENCE_TAG

    engine, _, _ = build_calibrated_poc_engine(seed=seed)
    return engine, "SYNTHETIC_2RC_POC_REFERENCE"


def _build_run_stem(laptop_id: str, label: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    lbl_slug = _sanitize_slug(label) if label else "Unlabeled"
    return f"{_sanitize_slug(laptop_id)}_{lbl_slug}_{ts}"


def _extract_snap_power(snap: dict[str, Any]) -> float | None:
    pwr = snap.get("power_pkg_w")
    return pwr if pwr is not None else snap.get("power_w")


def assess_measurement_quality(
    run: TelemetryRun,
    feat_res: FeatureResult,
    diag: DiagnosticReport,
    self_bench: IntrinsicBenchmarkResult | None = None,
    norm_summary: NormalizationSummary | None = None,
) -> dict[str, Any]:
    """Assess signal/protocol validity so aborted or OOD runs are not over-trusted."""
    sb = self_bench if self_bench is not None else run_intrinsic_self_benchmark(run, feat_res)
    aborted_ks = bool(run.metadata.get("aborted_kill_switch", False))
    aborted_usr = bool(run.metadata.get("aborted_user_cancel", False))
    if norm_summary is not None:
        effective_baseline_locked = bool(norm_summary.effective_baseline_locked)
        baseline_sigma = float(norm_summary.raw_baseline_sigma_c)
        detrended_sigma = float(norm_summary.detrended_baseline_sigma_c)
    else:
        eff_lock, raw_sig, det_sig, _, _ = evaluate_effective_baseline_lock(run, threshold_c=0.5)
        effective_baseline_locked = bool(eff_lock)
        baseline_sigma = float(raw_sig)
        detrended_sigma = float(det_sig)

    fit_rmse = float(feat_res.fit.rmse_c)
    r_fast = float(feat_res.features.get("R_fast", 0.0))
    tau_slow = float(feat_res.features.get("tau_slow", 0.0))
    boundary_hit = (r_fast <= 0.006) or (tau_slow >= 89.5)
    ood_alert = diag.status == "OOD_ALERT"

    reasons: list[str] = []
    if aborted_ks:
        ks_t = run.metadata.get("kill_switch_time_s")
        t_str = f"{float(ks_t):.1f}s" if ks_t is not None else "tengah uji"
        reasons.append(f"Uji dihentikan paksa oleh Kill-Switch suhu 95 °C pada t={t_str}.")
    if aborted_usr:
        reasons.append("Uji dibatalkan pengguna sebelum siklus 90 detik selesai.")
    if effective_baseline_locked is False:
        sig_txt = f"{baseline_sigma:.2f} °C" if np.isfinite(baseline_sigma) else "NaN"
        det_txt = (
            f", detrended={detrended_sigma:.2f} °C"
            if (np.isfinite(detrended_sigma) and abs(detrended_sigma - baseline_sigma) > 0.05)
            else ""
        )
        reasons.append(f"Baseline Phase 0 tidak stabil (sigma={sig_txt}{det_txt} >= 0.50 °C).")
    if fit_rmse > 3.5:
        reasons.append(f"Error model Foster 2-RC tinggi (RMSE={fit_rmse:.2f} °C > 3.50 °C).")
    if boundary_hit:
        reasons.append(
            f"Parameter 2-RC menyentuh batas optimiser (R_fast={r_fast:.4f}, tau_slow={tau_slow:.1f}s)."
        )
    if ood_alert:
        outliers = sorted(
            (
                (fname, float(info.get("z_from_optimal", 0.0)))
                for fname, info in diag.fisher_attributions.items()
                if abs(float(info.get("z_from_optimal", 0.0))) > 4.0
            ),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
        if outliers:
            driver_txt = ", ".join(f"{fn}={zv:+.1f}\u03c3" for fn, zv in outliers[:2])
            hint_h = (
                " — umum terjadi pada sensor LHM 1 Hz / Turbo Boost PL2->PL1 sebelum kalibrasi data riil"
                if outliers[0][0] == "H_loop"
                else ""
            )
            reasons.append(
                f"Sampel di luar distribusi referensi PoC (status={diag.status}, z_max={diag.z_max:.2f}; "
                f"pemicu utama: {driver_txt}{hint_h})."
            )
        else:
            reasons.append(
                f"Sampel di luar distribusi referensi PoC (status={diag.status}, z_max={diag.z_max:.2f})."
            )

    if aborted_ks or aborted_usr or (effective_baseline_locked is False and (fit_rmse > 3.5 or boundary_hit)):
        grade = "INVALID_RETEST_REQUIRED"
        effective_diag = "UNRELIABLE_RETEST_REQUIRED"
        next_step = (
            "Tutup aplikasi berat di latar belakang, tunggu suhu CPU idle < 65 °C "
            "(gunakan --wait-idle 30), pastikan perangkat berada di meja keras rata, lalu ulangi uji 90 detik."
        )
    elif ood_alert:
        grade = "CAUTION"
        effective_diag = f"SELF_BENCHMARK: {sb.verdict} (Quadrant: {diag.quadrant_label})"
        next_step = (
            f"Gunakan Standalone Self-Benchmark ({sb.verdict}: TIM={sb.tim_health_self:.1f}%, "
            f"Airflow={sb.airflow_health_self:.1f}%, Cooldown={sb.cooldown_efficiency_eta * 100.0:.1f}%) "
            f"serta 2-Axis Quadrant ({diag.quadrant_label}) dan abaikan argmax SVM OOD. "
            "Kumpulkan >= 4 rekaman riil berlabel per kelas (min. 2 kelas) agar model otomatis terkalibrasi ke REAL_FIELD_TRAINED."
        )
    elif effective_baseline_locked is False or fit_rmse > 3.5 or boundary_hit:
        grade = "CAUTION"
        effective_diag = f"CAUTION ({diag.predicted_class})"
        next_step = (
            "Kurva cukup terbaca namun ada deviasi stabilitas baseline/fit. "
            "Pertimbangkan uji ulang dalam kondisi idle tenang (--wait-idle 30) untuk baseline lebih presisi."
        )
    else:
        grade = "VALID"
        effective_diag = diag.predicted_class
        next_step = diag.quadrant_action

    return {
        "grade": grade,
        "reliable": grade == "VALID",
        "effective_diagnosis": effective_diag,
        "reasons": reasons,
        "recommended_next_step": next_step,
    }


def execute_real_world_test(
    *,
    source: str = "live",
    csv_path: Path | None = None,
    laptop_id: str | None = None,
    cpu_model: str | None = None,
    label: str = "",
    ambient_temp_c: float | None = 26.0,
    clock_base_mhz: float | None = None,
    surface_confirmed: bool = False,
    surface_description: str | None = "hard_flat_desk",
    kill_switch_c: float = DEFAULT_KILL_SWITCH_C,
    lhm_url: str = DEFAULT_LHM_URL,
    repaste_pair_id: str = "",
    repaste_stage: str = "",
    notes: str = "",
    data_dir: Path | None = None,
    out_dir: Path | None = None,
    mock_mode: bool = False,
    n_workers: int | None = None,
    wait_for_idle_s: float = 0.0,
    device_profile: str = "auto",
    progress_cb: Callable[[int, str, float, float | None, float], None] | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """Run one complete real-world Dual-Pulse acquisition or CSV test, save files, and diagnose."""
    root = resolve_workspace_root()
    data_dir = Path(data_dir) if data_dir is not None else (root / "data" / "real")
    out_dir = Path(out_dir) if out_dir is not None else (root / "outputs" / "real")
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys_info = detect_system_info()
    lap_id = _sanitize_slug(laptop_id or sys_info["laptop_id"])
    cpu_name = str(cpu_model or sys_info["cpu_model"])
    base_clk = float(clock_base_mhz) if (clock_base_mhz and clock_base_mhz > 0) else float(sys_info["clock_base_mhz"])
    clean_label = str(label).strip() if str(label).strip() in CLASS_NAMES else ""

    if source == "live":
        run = run_dual_pulse_probe(
            laptop_id=lap_id,
            cpu_model=cpu_name,
            ambient_temp_c=ambient_temp_c,
            clock_base_mhz=base_clk,
            surface_confirmed=surface_confirmed,
            surface_description=surface_description,
            kill_switch_c=kill_switch_c,
            lhm_url=lhm_url,
            mock_mode=mock_mode,
            n_workers=n_workers,
            wait_for_idle_s=wait_for_idle_s,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        if not mock_mode:
            run.metadata["data_origin"] = "REAL_FIELD_MEASURED"
    elif source == "csv":
        if csv_path is None:
            raise ValueError("csv_path is required when source='csv'.")
        run = load_csv_telemetry(
            csv_path,
            clock_base_mhz=base_clk,
            metadata={
                "laptop_id": lap_id,
                "cpu_model": cpu_name,
                "ambient_temp_c": ambient_temp_c,
                "surface_confirmed": bool(surface_confirmed),
                "data_origin": "REAL_FIELD_MEASURED",
            },
        )
    else:
        raise ValueError(f"Unsupported source {source!r}; expected 'live' or 'csv'.")

    stem = _build_run_stem(lap_id, clean_label or "Diagnosis")
    runs_dir = data_dir / "runs"
    saved_csv = save_telemetry_csv(run, runs_dir / f"{stem}.csv")

    norm_run, feat_res, norm_summary = normalize_run_and_extract_features(
        run, device_profile=device_profile
    )

    auto_tags: list[str] = []
    if run.metadata.get("aborted_kill_switch"):
        auto_tags.append("[ABORTED_KILL_SWITCH]")
    if run.metadata.get("aborted_user_cancel"):
        auto_tags.append("[ABORTED_USER_CANCEL]")
    if norm_summary.effective_baseline_locked is False:
        auto_tags.append("[UNSTABLE_BASELINE]")
    final_notes = notes.strip()
    if not final_notes and auto_tags:
        final_notes = " ".join(auto_tags)

    rel_csv = saved_csv.relative_to(data_dir).as_posix()
    meta_csv = data_dir / "metadata.csv"
    append_real_metadata(
        meta_csv,
        {
            "laptop_id": lap_id,
            "cpu_model": run.metadata.get("cpu_model", cpu_name),
            "label": clean_label,
            "surface_confirmed": True if (source == "live" or surface_confirmed) else False,
            "ambient_temp_c": ambient_temp_c if ambient_temp_c is not None else "",
            "clock_base_mhz": round(float(run.metadata.get("clock_base_mhz_used", base_clk)), 1),
            "repaste_pair_id": repaste_pair_id,
            "repaste_stage": repaste_stage,
            "csv_path": rel_csv,
            "notes": final_notes,
        },
    )

    self_bench: IntrinsicBenchmarkResult = run_intrinsic_self_benchmark(
        norm_run, feat_res, device_profile=norm_summary.resolved_profile
    )
    engine, model_source = get_diagnostic_engine(
        out_dir / "real_features.csv",
        device_profile=norm_summary.resolved_profile,
    )
    diag: DiagnosticReport = engine.diagnose(feat_res.vector)
    quality = assess_measurement_quality(
        norm_run, feat_res, diag, self_bench=self_bench, norm_summary=norm_summary
    )

    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    html_path = reports_dir / f"{stem}_report.html"
    title_tag = "MOCK_LIVE_TEST" if mock_mode else "REAL_FIELD_MEASURED"
    html_str = render_html_report(
        norm_run,
        feat_res,
        diag,
        title_tag=title_tag,
        self_benchmark=self_bench,
        norm_summary=norm_summary,
    )
    html_path.write_text(html_str, encoding="utf-8")

    # Recompute real dataset feature table & benchmark summary automatically
    real_summary = run_real_experiments(meta_csv, output_dir=out_dir, poc_engine=engine)

    return {
        "run_stem": stem,
        "laptop_id": lap_id,
        "cpu_model": str(run.metadata.get("cpu_model", cpu_name)),
        "device_profile": norm_summary.resolved_profile,
        "power_source": str(run.metadata.get("power_source", "sensor")),
        "model_source": model_source,
        "workers_used": int(run.metadata.get("workers_used", 0)),
        "baseline_locked": bool(run.metadata.get("baseline_locked", False)),
        "effective_baseline_locked": bool(norm_summary.effective_baseline_locked),
        "baseline_sigma_c": (
            None
            if not np.isfinite(float(run.metadata.get("baseline_sigma_c", float("nan"))))
            else round(float(run.metadata.get("baseline_sigma_c")), 3)
        ),
        "detrended_baseline_sigma_c": (
            None
            if not np.isfinite(norm_summary.detrended_baseline_sigma_c)
            else round(float(norm_summary.detrended_baseline_sigma_c), 3)
        ),
        "aborted_kill_switch": bool(run.metadata.get("aborted_kill_switch", False)),
        "aborted_user_cancel": bool(run.metadata.get("aborted_user_cancel", False)),
        "saved_csv": str(saved_csv),
        "metadata_csv": str(meta_csv),
        "html_report": str(html_path),
        "features": dict(feat_res.features),
        "fit_rmse_c": float(feat_res.fit.rmse_c),
        "raw_fit_rmse_c": float(norm_summary.raw_fit_rmse_c),
        "normalization": asdict(norm_summary),
        "self_benchmark": asdict(self_bench),
        "predicted_class": diag.predicted_class,
        "effective_diagnosis": quality["effective_diagnosis"],
        "measurement_quality": quality,
        "prediction_set": list(diag.prediction_set),
        "status": diag.status,
        "z_max": float(diag.z_max),
        "tim_health_index": float(diag.tim_health_index),
        "airflow_health_index": float(diag.airflow_health_index),
        "quadrant_label": diag.quadrant_label,
        "quadrant_action": diag.quadrant_action,
        "warnings": list(run.metadata.get("warnings", [])) + list(feat_res.warnings) + list(diag.warnings),
        "real_summary": real_summary,
    }


def execute_repaste_comparison(
    before_csv: Path,
    after_csv: Path,
    out_html: Path | None = None,
    real_features_csv: Path | None = None,
    device_profile: str = "auto",
) -> dict[str, Any]:
    """Compare two real telemetry CSV files (Before vs After Repaste) and optionally export HTML."""
    run_b = load_csv_telemetry(before_csv, metadata={"data_origin": "REAL_FIELD_MEASURED"})
    run_a = load_csv_telemetry(after_csv, metadata={"data_origin": "REAL_FIELD_MEASURED"})
    resolved_prof = detect_device_profile(run_a, device_profile)
    norm_b, feat_b, _ = normalize_run_and_extract_features(run_b, device_profile=resolved_prof)
    norm_a, feat_a, norm_sum_a = normalize_run_and_extract_features(run_a, device_profile=resolved_prof)

    engine, model_source = get_diagnostic_engine(real_features_csv, device_profile=resolved_prof)
    rep: RepasteReport = engine.compare_repaste_pair(feat_b, feat_a)

    html_out_str: str | None = None
    if out_html is not None:
        out_html = Path(out_html)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        html_str = render_html_report(
            norm_a,
            feat_a,
            rep.after,
            title_tag="REAL_FIELD_REPASTE_VALIDATION",
            repaste_report=rep,
            norm_summary=norm_sum_a,
        )
        out_html.write_text(html_str, encoding="utf-8")
        html_out_str = str(out_html)

    return {
        "model_source": model_source,
        "device_profile": resolved_prof,
        "before_class": rep.before.predicted_class,
        "after_class": rep.after.predicted_class,
        "conformal_transition": rep.conformal_transition,
        "delta_R_fast": float(rep.delta_R_fast),
        "delta_R_slow": float(rep.delta_R_slow),
        "delta_S_Z3s": float(rep.delta_S_Z3s),
        "delta_tim_health": float(rep.delta_tim_health),
        "delta_airflow_health": float(rep.delta_airflow_health),
        "improved": bool(rep.improved),
        "verdict": str(rep.verdict),
        "html_report": html_out_str,
    }


def execute_multi_device_comparison(
    csv_paths: list[Path],
    labels: list[str] | None = None,
    out_html: Path | None = None,
    device_profile: str = "auto",
) -> dict[str, Any]:
    """Compare two or more CSV logs from heterogeneous laptops/PCs on TDP-normalized physics."""
    if len(csv_paths) < 2:
        raise ValueError("Minimal 2 file CSV diperlukan untuk perbandingan antar-perangkat.")

    records: list[tuple[str, TelemetryRun, FeatureResult]] = []
    for idx, p in enumerate(csv_paths):
        path_obj = Path(p)
        if not path_obj.is_file():
            raise FileNotFoundError(f"File CSV tidak ditemukan: {path_obj}")
        dev_label = labels[idx] if (labels and idx < len(labels) and labels[idx].strip()) else path_obj.stem
        run = load_csv_telemetry(path_obj, metadata={"laptop_id": dev_label, "data_origin": "REAL_FIELD_MEASURED"})
        norm_run, feat, _ = normalize_run_and_extract_features(run, device_profile=device_profile)
        records.append((dev_label, norm_run, feat))

    comp = compare_multi_device_runs(records)
    html_out_str: str | None = None
    if out_html is not None:
        out_html = Path(out_html)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_multi_device_html_report(comp), encoding="utf-8")
        html_out_str = str(out_html)
    comp["html_report"] = html_out_str
    return comp


def run_readiness_selfcheck(
    lhm_url: str = DEFAULT_LHM_URL,
    verify_workers: bool = False,
) -> dict[str, Any]:
    """Run fast in-memory readiness self-check (no workspace files mutated)."""
    sys_info = detect_system_info()
    lhm_snap = fetch_lhm_snapshot(url=lhm_url, timeout_s=1.0)
    lhm_avail = bool(lhm_snap.get("available", False))
    lhm_pwr = _extract_snap_power(lhm_snap)
    if not lhm_avail:
        lhm_power_mode = "offline"
    elif lhm_pwr is not None:
        lhm_power_mode = "sensor"
    else:
        lhm_power_mode = "proxy_fallback"

    avail_ram_mb: int | None = None
    try:
        avail_ram_mb = int(psutil.virtual_memory().available // (1024 * 1024))
    except Exception:
        pass
    rec_workers = _resolve_default_workers(None)

    t_pkg_now = lhm_snap.get("temp_pkg_c")
    thermal_ready = True
    thermal_advisory: str | None = None
    if lhm_avail and t_pkg_now is not None and float(t_pkg_now) >= 70.0:
        thermal_ready = False
        thermal_advisory = (
            f"Suhu CPU saat ini tinggi ({float(t_pkg_now):.1f} C >= 70.0 C). "
            "Tutup aplikasi berat atau tunggu dingin (< 65 C) / pakai --wait-idle 30 sebelum uji 90 detik."
        )

    # 1. Verify Foster 2-RC recovery accuracy in memory
    p_idle = 8.0
    p_load = 48.0
    dP = np.zeros(N_SAMPLES, dtype=np.float64)
    dP[30:40] = p_load - p_idle
    dP[60:120] = p_load - p_idle
    dT = simulate_2rc_response(dP, R_fast=0.65, R_slow=0.80, tau_fast=2.0, tau_slow=32.0, dt_s=DT_S)
    load = np.full(N_SAMPLES, 4.0, dtype=np.float64)
    load[30:40] = 100.0
    load[60:120] = 100.0
    clk = np.full(N_SAMPLES, 2400.0, dtype=np.float64)
    clk[30:40] = 3800.0
    clk[60:120] = 3600.0
    synth_run = TelemetryRun(
        time_s=np.arange(N_SAMPLES, dtype=np.float64) * DT_S,
        temp_pkg_c=40.0 + dT,
        temp_cores_c=np.tile((40.0 + dT)[:, None], (1, 4)),
        clock_mhz=clk,
        power_w=p_idle + dP,
        cpu_load_pct=load,
        metadata={"laptop_id": "SELFCHECK", "data_origin": "SELFCHECK_IN_MEMORY"},
    )
    feat = extract_features(synth_run)
    r_fast_err = abs(feat.fit.R_fast - 0.65) / 0.65
    r_slow_err = abs(feat.fit.R_slow - 0.80) / 0.80
    locked_ok, _ = check_baseline_lock(synth_run.temp_pkg_c[:30])

    # 2. Verify Conformal engine loads and diagnoses cleanly
    engine, model_source = get_diagnostic_engine()
    diag = engine.diagnose(feat.vector)

    # 3. Optional real multi-worker spawn stress check (pure-stdlib pool)
    worker_spawn_ok: bool | None = None
    worker_spawn_error: str | None = None
    if verify_workers:
        workers: list[Any] = []
        work_event: Any | None = None
        stop_event: Any | None = None
        try:
            mp_ctx = mp.get_context("spawn")
            workers, work_event, stop_event = _start_burn_pool(rec_workers, mp_ctx)
            work_event.set()
            time.sleep(0.15)
            work_event.clear()
            bad_exits = [
                p.exitcode
                for p in workers
                if not p.is_alive() and p.exitcode not in (0, None)
            ]
            _stop_burn_workers(workers, stop_event, immediate_terminate=True, work_event=work_event)
            workers = []
            if bad_exits:
                worker_spawn_ok = False
                worker_spawn_error = f"Worker exited abnormally: {bad_exits}"
            elif len(mp.active_children()) != 0:
                worker_spawn_ok = False
                worker_spawn_error = "Lingering child processes remained after pool shutdown."
            else:
                worker_spawn_ok = True
        except Exception as exc:
            _stop_burn_workers(workers, stop_event, immediate_terminate=True, work_event=work_event)
            worker_spawn_ok = False
            worker_spawn_error = f"{type(exc).__name__}: {exc}"

    ready = bool(
        r_fast_err < 0.05
        and r_slow_err < 0.05
        and locked_ok
        and np.all(np.isfinite(feat.vector))
        and diag.predicted_class in CLASS_NAMES
        and (worker_spawn_ok is not False)
    )
    out: dict[str, Any] = {
        "ready": ready,
        "system_info": sys_info,
        "available_ram_mb": avail_ram_mb,
        "recommended_workers": rec_workers,
        "lhm_bundled_available": has_bundled_lhm(resolve_workspace_root()),
        "lhm_available": lhm_avail,
        "lhm_url": lhm_url,
        "lhm_pkg_temp_c": t_pkg_now,
        "lhm_power_w": lhm_pwr,
        "lhm_power_mode": lhm_power_mode,
        "lhm_clock_mhz": lhm_snap.get("clock_mhz"),
        "lhm_cpu_load_pct": lhm_snap.get("cpu_load_pct"),
        "lhm_error": lhm_snap.get("error"),
        "thermal_ready": thermal_ready,
        "thermal_advisory": thermal_advisory,
        "foster_2rc_r_fast_err_pct": round(r_fast_err * 100.0, 3),
        "foster_2rc_r_slow_err_pct": round(r_slow_err * 100.0, 3),
        "conformal_engine_status": model_source,
        "sample_diagnosis": diag.predicted_class,
    }
    if verify_workers:
        out["worker_spawn_ok"] = worker_spawn_ok
        out["worker_spawn_count"] = rec_workers
        out["worker_spawn_error"] = worker_spawn_error
    return out
