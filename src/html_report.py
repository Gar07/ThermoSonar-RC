"""Self-contained HTML Diagnostic Report Generator & CLI for ThermoSonar-RC.

Generates a single standalone HTML file with three embedded base64 300-DPI PNG
diagnostic plots:
1. Dual-Pulse Delta T(t) & empirical vs Foster 2-RC impedance Z_th(t) fit
2. Normalized Power-Temperature Hysteresis Phase Loop (P_tilde, dT_tilde)
3. 2-Axis Diagnostic Quadrant (TIM Health vs Airflow Health) & Fisher Attributions

CLI usage:
    python -m src.html_report --demo outputs/poc_synthetic/demo_diagnostic_report.html
    python -m src.html_report --csv data/real/run.csv --out output/report.html
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import html
import io
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from .device_normalization import (
    DEVICE_PROFILES,
    build_calibrated_desktop_engine,
    normalize_run_and_extract_features,
)
from .diagnose import DiagnosticReport, QUADRANT_THRESHOLD, RepasteReport, ThermalDiagnosticEngine
from .features import FEATURE_NAMES, FeatureResult, extract_features
from .models import DATASET_ORIGIN_SYNTHETIC_POC, generate_synthetic_poc_dataset
from .probe import PHASES, TelemetryRun, load_csv_telemetry
from .self_benchmark import IntrinsicBenchmarkResult, run_intrinsic_self_benchmark


def _fig_to_base64_png(fig: plt.Figure) -> str:
    """Serialize a Matplotlib figure to a base64 PNG data URI payload."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def plot_dual_pulse_and_fit(run: TelemetryRun, feat_res: FeatureResult) -> plt.Figure:
    """Plot Dual-Pulse thermal rise and empirical vs Foster 2-RC impedance fit."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    phase_colors = ["#eef5f9", "#fde8e8", "#f4f6f8", "#fff3e0", "#eef7ee"]
    for ax in (ax1, ax2):
        for idx_p, (_, s_idx, e_idx, _) in enumerate(PHASES):
            ax.axvspan(s_idx * 0.5, e_idx * 0.5, color=phase_colors[idx_p], alpha=0.55, zorder=0)

    t0 = float(np.nanmedian(run.temp_pkg_c[:30]))
    dT = run.temp_pkg_c - t0
    ax1.plot(run.time_s, dT, color="#1f78b4", linewidth=1.8, label=r"$\Delta T(t)$ [°C]")
    ax1_r = ax1.twinx()
    ax1_r.plot(run.time_s, run.power_w, color="#ff7f00", linewidth=1.1, alpha=0.75, label="Power [W]")
    ax1_r.set_ylabel("Power [W]", color="#d95f02", fontsize=9)
    ax1.set_title("Dual-Pulse 90s Thermal & Power Trace", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel(r"$\Delta T(t)$ [°C]", color="#1f78b4")
    ax1.grid(alpha=0.25)

    fit = feat_res.fit
    ax2.plot(run.time_s, feat_res.z_th_emp, color="#6a3d9a", alpha=0.45, linewidth=1.4, label=r"Empirical $Z_{\mathrm{th}}$")
    ax2.plot(
        run.time_s,
        fit.z_th_fit,
        color="#e31a1c",
        linestyle="--",
        linewidth=1.8,
        label=f"2-RC Fit (Rf={fit.R_fast:.2f}, Rs={fit.R_slow:.2f}, RMSE={fit.rmse_c:.2f}°C)",
    )
    ax2.set_title("Foster 2-RC Step-Impedance Identification", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel(r"$Z_{\mathrm{th}}(t)$ [°C/W]")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    return fig


def plot_hysteresis_loop(run: TelemetryRun, feat_res: FeatureResult) -> plt.Figure:
    """Plot normalized Power-Temperature Hysteresis Phase Loop (P_tilde, dT_tilde)."""
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    t0 = float(np.nanmedian(run.temp_pkg_c[:30]))
    p0 = float(np.nanmedian(run.power_w[:30]))
    dT = run.temp_pkg_c - t0
    dP = np.maximum(run.power_w - p0, 0.0)
    x_norm = (dP - np.min(dP)) / max(float(np.max(dP) - np.min(dP)), 1e-9)
    y_norm = (dT - np.min(dT)) / max(float(np.max(dT) - np.min(dT)), 1e-9)

    ax.plot(x_norm[60:], y_norm[60:], color="#7570b3", linewidth=1.9, label="Phase 3–4 Trajectory (30–90 s)")
    ax.fill(x_norm[60:], y_norm[60:], color="#7570b3", alpha=0.18)
    ax.plot([0.0, 1.0], [0.0, 1.0], color="#888888", linestyle=":", linewidth=1.0, label="Zero-Lag Reference")
    ax.set_title(f"Power–Temperature Hysteresis Loop ($H_{{loop}} = {feat_res.features['H_loop']:.4f}$)", fontsize=10, fontweight="bold")
    ax.set_xlabel(r"Normalized Power $\tilde{P}$")
    ax.set_ylabel(r"Normalized Rise $\widetilde{\Delta T}$")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def plot_quadrant_and_fisher(diag: DiagnosticReport) -> plt.Figure:
    """Plot 2-Axis Diagnostic Quadrant position alongside Fisher Attribution bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    ax1.axvline(QUADRANT_THRESHOLD, color="#444444", linestyle="--", linewidth=1.2)
    ax1.axhline(QUADRANT_THRESHOLD, color="#444444", linestyle="--", linewidth=1.2)
    ax1.text(80.0, 88.0, "Optimal", ha="center", va="center", fontsize=9, fontweight="bold", color="#1b9e77")
    ax1.text(80.0, 20.0, "Airflow_Bottleneck", ha="center", va="center", fontsize=9, fontweight="bold", color="#d95f02")
    ax1.text(25.0, 88.0, "TIM_Degraded", ha="center", va="center", fontsize=9, fontweight="bold", color="#7570b3")
    ax1.text(25.0, 20.0, "Compound_Critical", ha="center", va="center", fontsize=9, fontweight="bold", color="#e7298a")

    marker_color = "#1b9e77" if diag.status == "CERTAIN" else ("#e6ab02" if diag.status == "AMBIGUOUS" else "#d95f02")
    ax1.scatter(
        [diag.tim_health_index],
        [diag.airflow_health_index],
        s=160,
        color=marker_color,
        edgecolors="black",
        linewidths=1.4,
        zorder=5,
        label=f"{diag.predicted_class} ({diag.status})",
    )
    ax1.set_xlim(-3.0, 103.0)
    ax1.set_ylim(-3.0, 103.0)
    ax1.set_xlabel("TIM Health Index [0–100%]")
    ax1.set_ylabel("Airflow Health Index [0–100%]")
    ax1.set_title("2-Axis Diagnostic Quadrant", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, loc="lower left")

    items = sorted(diag.fisher_attributions.items(), key=lambda kv: kv[1]["pct"])
    names = [k for k, _ in items]
    pcts = [float(v["pct"]) for _, v in items]
    dirs = [str(v["direction"]) for _, v in items]
    colors = ["#e31a1c" if d == "+" else "#1f78b4" for d in dirs]
    bars = ax2.barh(np.arange(len(names)), pcts, color=colors)
    ax2.set_yticks(np.arange(len(names)))
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_xlabel("Fisher Attribution Contribution [%]")
    ax2.set_title("Explainable Fisher Attribution", fontsize=10, fontweight="bold")
    ax2.set_xlim(0.0, max(pcts + [10.0]) * 1.22)
    ax2.grid(axis="x", alpha=0.25)
    for bar, pct, d in zip(bars, pcts, dirs):
        ax2.text(pct + 0.8, bar.get_y() + bar.get_height() / 2.0, f"{pct:.1f}% ({d})", va="center", fontsize=8)

    fig.tight_layout()
    return fig


def render_html_report(
    run: TelemetryRun,
    feature_result: FeatureResult,
    diag_report: DiagnosticReport,
    title_tag: str | None = None,
    repaste_report: RepasteReport | None = None,
    self_benchmark: IntrinsicBenchmarkResult | None = None,
    norm_summary: Any | None = None,
) -> str:
    """Render a standalone self-contained HTML diagnostic report with base64 plots."""
    sb = self_benchmark if self_benchmark is not None else run_intrinsic_self_benchmark(run, feature_result)
    origin = str(title_tag or run.metadata.get("data_origin") or DATASET_ORIGIN_SYNTHETIC_POC)
    laptop_id = html.escape(str(run.metadata.get("laptop_id", "unknown_laptop")))
    cpu_model = html.escape(str(run.metadata.get("cpu_model", "Unknown CPU")))
    power_src = html.escape(str(run.metadata.get("power_source", "sensor")))
    dev_profile_val = (
        str(norm_summary.resolved_profile)
        if norm_summary is not None
        else str(run.metadata.get("device_profile", sb.device_profile))
    )
    dev_profile_badge = html.escape(dev_profile_val.upper())
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    b64_profiles = _fig_to_base64_png(plot_dual_pulse_and_fit(run, feature_result))
    b64_hyst = _fig_to_base64_png(plot_hysteresis_loop(run, feature_result))
    b64_quad = _fig_to_base64_png(plot_quadrant_and_fisher(diag_report))

    status_badge_color = {
        "CERTAIN": "#1b9e77",
        "AMBIGUOUS": "#d97706",
        "OOD_ALERT": "#dc2626",
    }.get(diag_report.status, "#334155")

    pred_set_str = ", ".join(html.escape(c) for c in diag_report.prediction_set) or "EMPTY SET (OOD)"
    feat_rows_html = "\n".join(
        f"<tr><td><code>{html.escape(fname)}</code></td>"
        f"<td>{feature_result.features[fname]:.4f}</td>"
        f"<td>{diag_report.fisher_attributions[fname]['pct']:.2f}% ({html.escape(diag_report.fisher_attributions[fname]['direction'])})</td>"
        f"<td>{diag_report.fisher_attributions[fname]['z_from_optimal']:+.2f}</td></tr>"
        for fname in FEATURE_NAMES
    )

    prob_rows_html = "\n".join(
        f"<tr><td><code>{html.escape(cls)}</code></td><td>{prob:.4f} ({prob*100:.1f}%)</td></tr>"
        for cls, prob in diag_report.probabilities.items()
    )

    warns_all = list(run.metadata.get("warnings", [])) + list(feature_result.warnings) + list(diag_report.warnings)
    warns_html = (
        "<ul>" + "".join(f"<li>{html.escape(str(w))}</li>" for w in warns_all) + "</ul>"
        if warns_all
        else "<p>No runtime warnings.</p>"
    )

    aborted_ks = bool(run.metadata.get("aborted_kill_switch", False))
    aborted_usr = bool(run.metadata.get("aborted_user_cancel", False))
    baseline_locked = run.metadata.get("baseline_locked", True)
    effective_baseline_locked = (
        bool(norm_summary.effective_baseline_locked)
        if norm_summary is not None
        else run.metadata.get("effective_baseline_locked", baseline_locked)
    )
    fit_rmse = float(feature_result.fit.rmse_c)
    is_ood = diag_report.status == "OOD_ALERT"

    quality_banner_html = ""
    if aborted_ks or aborted_usr or (effective_baseline_locked is False) or fit_rmse > 3.5 or is_ood:
        is_invalid = aborted_ks or aborted_usr or (effective_baseline_locked is False and fit_rmse > 3.5)
        banner_bg = "#fef2f2" if is_invalid else "#fffbeb"
        banner_border = "#dc2626" if is_invalid else "#d97706"
        banner_title = (
            "INVALID / RETEST REQUIRED — Hasil Pengukuran Tidak Valid"
            if is_invalid
            else "CAUTION / OOD ALERT — Verifikasi Domain Perangkat"
        )
        notes_list: list[str] = []
        if aborted_ks:
            notes_list.append("Uji dihentikan oleh Hard Kill-Switch 95 °C sebelum siklus 90s selesai.")
        if aborted_usr:
            notes_list.append("Uji dihentikan pengguna sebelum siklus 90s selesai.")
        if effective_baseline_locked is False:
            sig = run.metadata.get("baseline_sigma_c")
            sig_str = f"{float(sig):.2f} °C" if sig is not None and np.isfinite(float(sig)) else "N/A"
            notes_list.append(f"Baseline Phase 0 tidak stabil (sigma = {sig_str} >= 0.50 °C).")
        if fit_rmse > 3.5:
            notes_list.append(f"Fit RMSE Foster 2-RC tinggi ({fit_rmse:.2f} °C > 3.50 °C).")
        if is_ood:
            notes_list.append(
                f"Sampel berada di luar distribusi PoC laptop standar (z_max = {diag_report.z_max:.2f}); "
                f"kelas mentah SVM ({diag_report.predicted_class}) jangan dipercaya — gunakan 2-Axis Physical Quadrant "
                f"({diag_report.quadrant_label}: TIM={diag_report.tim_health_index:.1f}%, Airflow={diag_report.airflow_health_index:.1f}%) "
                "sebagai indikator fisik selama model belum dikalibrasi ke data riil."
            )
        notes_li = "".join(f"<li>{html.escape(n)}</li>" for n in notes_list)
        advice_html = (
            f"<strong>Acuan Fisik:</strong> Skor 2-Axis Quadrant menunjukkan <code>{html.escape(diag_report.quadrant_label)}</code> "
            f"(TIM={diag_report.tim_health_index:.1f}%, Airflow={diag_report.airflow_health_index:.1f}%). "
            "Untuk kalibrasi otomatis ke <code>REAL_FIELD_TRAINED</code>, kumpulkan &ge; 4 sampel berlabel per kelas (min. 2 kelas)."
            if (is_ood and not is_invalid)
            else "<strong>Saran:</strong> Tutup aplikasi berat di latar belakang, tunggu suhu CPU idle &lt; 65 °C (<code>--wait-idle 30</code>), "
                 "pastikan permukaan keras &amp; rata, lalu ulangi uji 90 detik."
        )
        quality_banner_html = f"""
    <div class="card" style="background:{banner_bg}; border:2px solid {banner_border}; margin-bottom:18px;">
      <h2 style="margin:0 0 6px 0; color:{banner_border}; font-size:1.08rem;">{html.escape(banner_title)}</h2>
      <ul style="margin:0 0 8px 18px; padding:0;">{notes_li}</ul>
      <p style="margin:0; font-size:0.9rem;">{advice_html}</p>
    </div>"""

    repaste_html = ""
    if repaste_report is not None:
        repaste_html = f"""
        <section class="card">
          <h2>Before–After Repaste Paired Validation</h2>
          <p><strong>Transition:</strong> {html.escape(repaste_report.conformal_transition)} |
             <strong>Verdict:</strong> <code>{html.escape(repaste_report.verdict)}</code></p>
          <table>
            <thead><tr><th>Metric</th><th>Delta (After − Before)</th></tr></thead>
            <tbody>
              <tr><td>&Delta;R_fast [°C/W]</td><td>{repaste_report.delta_R_fast:+.4f}</td></tr>
              <tr><td>&Delta;R_slow [°C/W]</td><td>{repaste_report.delta_R_slow:+.4f}</td></tr>
              <tr><td>&Delta;S_Z3s [°C/(W·s)]</td><td>{repaste_report.delta_S_Z3s:+.4f}</td></tr>
              <tr><td>&Delta;TIM Health Index [%]</td><td>{repaste_report.delta_tim_health:+.2f}%</td></tr>
              <tr><td>&Delta;Airflow Health Index [%]</td><td>{repaste_report.delta_airflow_health:+.2f}%</td></tr>
            </tbody>
          </table>
        </section>"""

    card_headline = html.escape(diag_report.quadrant_label if is_ood else diag_report.predicted_class)
    card_sub_note = (
        f'<div style="font-size:0.78rem; color:#64748b; margin-top:4px;">Physical Quadrant (Raw SVM: {html.escape(diag_report.predicted_class)} &mdash; OOD)</div>'
        if is_ood
        else ""
    )

    norm_notes = (
        list(norm_summary.notes)
        if norm_summary is not None
        else list(run.metadata.get("normalization_notes", []))
    )
    norm_notes_html = (
        "<div style='margin-top:10px; padding:8px 12px; background:#f0f9ff; border:1px solid #bae6fd; border-radius:6px; font-size:0.84rem; color:#0c4a6e;'>"
        f"<strong>Device &amp; Sensor Normalization ({dev_profile_badge}):</strong> "
        + " &bull; ".join(html.escape(str(n)) for n in norm_notes)
        + "</div>"
        if norm_notes
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ThermoSonar-RC Diagnostic Report [{html.escape(origin)}]</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
    .container {{ max-width: 1120px; margin: 0 auto; }}
    .header {{ background: #0f172a; color: #f8fafc; padding: 20px 24px; border-radius: 10px; margin-bottom: 20px; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; color: #fff; background: {status_badge_color}; }}
    .origin-tag {{ display: inline-block; padding: 3px 9px; border-radius: 6px; font-size: 0.8rem; font-weight: 700; background: #1e293b; border: 1px solid #475569; color: #38bdf8; margin-left: 8px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    .metric {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.92rem; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    img.plot {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; margin-top: 8px; }}
    .subgrid {{ display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 16px; }}
    @media (max-width: 820px) {{ .subgrid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1 style="margin:0 0 6px 0; font-size:1.5rem;">ThermoSonar-RC Diagnostic Report <span class="origin-tag">{html.escape(origin)}</span></h1>
      <div style="font-size:0.9rem; color:#cbd5e1;">
        Device: <strong>{laptop_id}</strong> | CPU: {cpu_model} | Profile: <code>{dev_profile_badge}</code> | Power Source: <code>{power_src}</code> | Generated: {generated_at}
      </div>
    </div>

    {quality_banner_html}

    <div class="grid">
      <div class="card">
        <div style="font-size:0.85rem; color:#64748b;">Predicted Root Cause</div>
        <div class="metric">{card_headline}</div>
        {card_sub_note}
        <div style="margin-top:6px;"><span class="badge">{html.escape(diag_report.status)}</span></div>
      </div>
      <div class="card">
        <div style="font-size:0.85rem; color:#64748b;">Conformal Set (&alpha; = {diag_report.alpha:.2f}, q&#770; = {diag_report.q_hat:.3f})</div>
        <div style="font-size:1.05rem; font-weight:600; margin-top:6px;">{{{pred_set_str}}}</div>
        <div style="font-size:0.85rem; color:#475569; margin-top:6px;">OOD Distance z<sub>max</sub> = {diag_report.z_max:.2f}</div>
      </div>
      <div class="card">
        <div style="font-size:0.85rem; color:#64748b;">TIM Health Index</div>
        <div class="metric">{diag_report.tim_health_index:.1f}%</div>
        <div style="font-size:0.85rem; color:#475569; margin-top:6px;">Fast Mode R<sub>fast</sub> = {feature_result.features['R_fast']:.3f} °C/W</div>
      </div>
      <div class="card">
        <div style="font-size:0.85rem; color:#64748b;">Airflow Health Index</div>
        <div class="metric">{diag_report.airflow_health_index:.1f}%</div>
        <div style="font-size:0.85rem; color:#475569; margin-top:6px;">Slow Mode R<sub>slow</sub> = {feature_result.features['R_slow']:.3f} °C/W</div>
      </div>
    </div>

    <section class="card">
      <h2>Standalone Intrinsic Self-Benchmark (Zero-Dataset Device-Independent Physics)</h2>
      <p style="margin-top:0;">
        <strong>Self-Benchmark Verdict:</strong> <code>{html.escape(sb.verdict)}</code> |
        <strong>Power Regime:</strong> <code>{html.escape(sb.power_regime)}</code> (&Delta;P<sub>sust</sub> = {sb.sustained_delta_power_w:.1f} W, scale s<sub>P</sub> = {sb.convective_scale_factor:.2f}) |
        <strong>Composite Score:</strong> <strong>{sb.composite_efficiency:.1f}%</strong>
      </p>
      <table>
        <thead>
          <tr>
            <th>TIM Self-Health</th>
            <th>Airflow Self-Health</th>
            <th>30s Cooldown Recovery (&eta;<sub>cool</sub>)</th>
            <th>Modal Partition (&Phi;<sub>fast</sub>)</th>
            <th>Thermal Headroom</th>
            <th>Clock Retention (R<sub>clock</sub>)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>{sb.tim_health_self:.1f}%</strong></td>
            <td><strong>{sb.airflow_health_self:.1f}%</strong></td>
            <td>{sb.cooldown_efficiency_eta * 100.0:.1f}%</td>
            <td>{sb.modal_partition_phi:.3f}</td>
            <td>{sb.thermal_headroom_pct:.1f}%</td>
            <td>{sb.clock_retention:.3f}</td>
          </tr>
        </tbody>
      </table>
      <p style="font-size:0.88rem; color:#334155; margin-bottom:0;">{html.escape(sb.summary)}</p>
      {norm_notes_html}
    </section>

    <section class="card">
      <h2>Recommended Maintenance Action ({html.escape(diag_report.quadrant_label)})</h2>
      <p>{html.escape(diag_report.quadrant_action)}</p>
      <p style="font-size:0.85rem; color:#64748b; margin-bottom:0;">
        Safety protocol reminder: conduct active Dual-Pulse tests only on a hard, flat surface (prohibit cloth/bed/mousepad); hard kill-switch active at 95 °C.
      </p>
    </section>

    <section class="card">
      <h2>1. Dual-Pulse 90s Trace &amp; Foster 2-RC Identification (RMSE = {feature_result.fit.rmse_c:.3f} °C)</h2>
      <img class="plot" src="data:image/png;base64,{b64_profiles}" alt="Dual-Pulse 2-RC Profiles" />
    </section>

    <div class="subgrid">
      <section class="card">
        <h2>2. 2-Axis Diagnostic Quadrant &amp; Fisher Attribution</h2>
        <img class="plot" src="data:image/png;base64,{b64_quad}" alt="Diagnostic Quadrant and Fisher Attribution" />
      </section>
      <section class="card">
        <h2>3. Power–Temperature Hysteresis Loop</h2>
        <img class="plot" src="data:image/png;base64,{b64_hyst}" alt="Power-Temperature Hysteresis Loop" />
      </section>
    </div>

    <div class="subgrid">
      <section class="card">
        <h2>Extracted 7 Hardware-Agnostic Features</h2>
        <table>
          <thead><tr><th>Feature</th><th>Value</th><th>Fisher Share</th><th>z vs Optimal</th></tr></thead>
          <tbody>{feat_rows_html}</tbody>
        </table>
      </section>
      <section class="card">
        <h2>Posterior Class Probabilities &amp; Diagnostics</h2>
        <table>
          <thead><tr><th>Class</th><th>Probability</th></tr></thead>
          <tbody>{prob_rows_html}</tbody>
        </table>
        <h3 style="margin-top:16px;">Diagnostics &amp; Warnings</h3>
        {warns_html}
      </section>
    </div>

    {repaste_html}
  </div>
</body>
</html>
"""


def render_multi_device_html_report(comp: dict[str, Any]) -> str:
    """Render a standalone HTML Cross-Device Normalized Thermal Benchmark Comparison."""
    devices = comp.get("devices", [])
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    names = [str(d["device_id"])[:24] for d in devices]
    x = np.arange(len(names))
    w = 0.26
    tim_vals = [float(d["tim_health_self"]) for d in devices]
    air_vals = [float(d["airflow_health_self"]) for d in devices]
    cmp_vals = [float(d["composite_efficiency"]) for d in devices]

    ax.bar(x - w, tim_vals, width=w, label="TIM Self-Health [%]", color="#7570b3")
    ax.bar(x, air_vals, width=w, label="Airflow Self-Health [%]", color="#1b9e77")
    ax.bar(x + w, cmp_vals, width=w, label="Composite Efficiency [%]", color="#1f78b4")
    ax.axhline(60.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Healthy Threshold (60%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("Normalized Health Score [0-100%]")
    ax.set_title("Cross-Device TDP-Normalized Thermal Efficiency Comparison", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    b64_chart = _fig_to_base64_png(fig)

    rows_html = "\n".join(
        f"<tr>"
        f"<td><strong>#{int(d['rank'])}</strong></td>"
        f"<td><strong>{html.escape(str(d['device_id']))}</strong><br><span style='font-size:0.8rem;color:#64748b;'>{html.escape(str(d['cpu_model']))}</span></td>"
        f"<td><code>{html.escape(str(d['power_regime']))}</code><br>&Delta;P={float(d['sustained_delta_power_w']):.1f}W</td>"
        f"<td>{float(d['t_peak_c']):.1f} °C</td>"
        f"<td>{float(d['R_fast']):.3f} / {float(d['R_slow']):.3f}</td>"
        f"<td>{float(d['cooldown_efficiency_eta']) * 100.0:.1f}%</td>"
        f"<td><strong>{float(d['tim_health_self']):.1f}%</strong></td>"
        f"<td><strong>{float(d['airflow_health_self']):.1f}%</strong></td>"
        f"<td><strong>{float(d['composite_efficiency']):.1f}%</strong></td>"
        f"<td><code>{html.escape(str(d['verdict']))}</code></td>"
        f"</tr>"
        for d in devices
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ThermoSonar-RC Cross-Device Thermal Benchmark Comparison</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    .header {{ background: #0f172a; color: #f8fafc; padding: 20px 24px; border-radius: 10px; margin-bottom: 18px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    img.plot {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1 style="margin:0 0 6px 0; font-size:1.5rem;">ThermoSonar-RC Cross-Device Thermal Comparison</h1>
      <div style="font-size:0.9rem; color:#cbd5e1;">
        Devices Compared: <strong>{int(comp.get('n_devices', 0))}</strong> |
        Top Thermal Efficiency: <strong>{html.escape(str(comp.get('best_overall_device', '-')))}</strong> |
        Generated: {generated_at}
      </div>
    </div>
    <section class="card">
      <h2>TDP-Normalized &amp; Dimensionless Efficiency Chart</h2>
      <img class="plot" src="data:image/png;base64,{b64_chart}" alt="Cross-Device Thermal Comparison" />
      <p style="font-size:0.88rem; color:#475569; margin-bottom:0;">{html.escape(str(comp.get('methodology_note', '')))}</p>
    </section>
    <section class="card">
      <h2>Ranked Device Breakdown</h2>
      <table>
        <thead>
          <tr>
            <th>Rank</th><th>Device / CPU</th><th>Power Regime</th><th>T<sub>peak</sub></th>
            <th>R<sub>fast</sub> / R<sub>slow</sub> [°C/W]</th><th>Cooldown 30s</th>
            <th>TIM Self</th><th>Airflow Self</th><th>Composite</th><th>Verdict</th>
          </tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""


def build_calibrated_poc_engine(seed: int = 42) -> tuple[ThermalDiagnosticEngine, list[TelemetryRun], np.ndarray]:
    """Fit and calibrate a ThermalDiagnosticEngine on the synthetic 2-RC PoC corpus."""
    runs, x_df, y, _ = generate_synthetic_poc_dataset(n_per_class_per_laptop=10, seed=seed)
    x_mat = x_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    idx = np.arange(len(y))
    i_tr_cal, _ = train_test_split(idx, test_size=0.25, stratify=y, random_state=seed)
    i_tr, i_cal = train_test_split(i_tr_cal, test_size=0.33, stratify=y[i_tr_cal], random_state=seed)
    engine = ThermalDiagnosticEngine(alpha=0.10, random_state=seed)
    engine.fit(x_mat[i_tr], y[i_tr])
    engine.calibrate(x_mat[i_cal], y[i_cal])
    return engine, runs, y


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ThermoSonar-RC Standalone HTML Diagnostic Report CLI")
    parser.add_argument("--demo", type=Path, default=None, help="Generate demo PoC HTML report to this path.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional HWiNFO64/LHM CSV telemetry file.")
    parser.add_argument("--out", type=Path, default=None, help="Output HTML path when using --csv.")
    parser.add_argument(
        "--device-profile",
        choices=list(DEVICE_PROFILES),
        default="auto",
        help="Form-factor & sensor normalization profile (auto|laptop|desktop|raw).",
    )
    args = parser.parse_args(argv)

    engine, runs, y = build_calibrated_poc_engine(seed=42)

    if args.demo is not None:
        idx_tim = int(np.where(y == "TIM_Degraded")[0][0])
        idx_opt = int(np.where(y == "Optimal")[0][0])
        run = runs[idx_tim]
        feat_res = extract_features(run)
        diag = engine.diagnose(feat_res.vector)
        repaste = engine.compare_repaste_pair(runs[idx_tim], runs[idx_opt])
        html_str = render_html_report(
            run,
            feat_res,
            diag,
            title_tag=DATASET_ORIGIN_SYNTHETIC_POC,
            repaste_report=repaste,
        )
        args.demo.parent.mkdir(parents=True, exist_ok=True)
        args.demo.write_text(html_str, encoding="utf-8")
        print(f"[ThermoSonar-RC] Demo HTML report saved to {args.demo}")
        return 0

    if args.csv is not None:
        out_path = args.out or args.csv.with_suffix(".html")
        run = load_csv_telemetry(args.csv)
        norm_run, feat_res, norm_sum = normalize_run_and_extract_features(
            run, device_profile=args.device_profile
        )
        active_engine = (
            build_calibrated_desktop_engine(seed=42)
            if norm_sum.resolved_profile == "desktop"
            else engine
        )
        diag = active_engine.diagnose(feat_res.vector)
        html_str = render_html_report(
            norm_run,
            feat_res,
            diag,
            title_tag=str(run.metadata.get("data_origin", "REAL_CSV_FIELD_DIAGNOSIS")),
            norm_summary=norm_sum,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html_str, encoding="utf-8")
        print(f"[ThermoSonar-RC] CSV HTML report saved to {out_path}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
