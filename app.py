"""ThermoSonar-RC Interactive Web Diagnostic Studio (Streamlit).

Author: Gilbert Aldrich Rumahorbo (Gar2007 / @Gar07)

Provides 5 integrated diagnostic workflows in one lightweight app:
1. Synthetic 2-RC PoC Diagnosis, Standalone Self-Benchmark, & 2-Axis Quadrant
2. CSV Telemetry Upload (HWiNFO64 / LibreHardwareMonitor) with graceful error handling
3. Live LibreHardwareMonitor HTTP API Probe & Hardware Safety Guardrails (95 °C kill-switch)
4. Paired Before-After Repaste Validation
5. Cross-Device Normalized Benchmark Comparison & Honest Real-Field Slot Status
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from src.device_normalization import DEVICE_PROFILES, normalize_run_and_extract_features
from src.diagnose import DiagnosticReport, ThermalDiagnosticEngine
from src.features import FEATURE_NAMES, FeatureResult, extract_features
from src.html_report import (
    plot_dual_pulse_and_fit,
    plot_hysteresis_loop,
    plot_quadrant_and_fisher,
    render_html_report,
)
from src.models import CLASS_NAMES, DATASET_ORIGIN_SYNTHETIC_POC, generate_synthetic_poc_dataset
from src.probe import DEFAULT_LHM_URL, TelemetryRun, fetch_lhm_snapshot, load_csv_telemetry
from src.real_runner import detect_system_info, execute_real_world_test, get_diagnostic_engine
from src.self_benchmark import compare_multi_device_runs, run_intrinsic_self_benchmark

PROJECT_ROOT = Path(__file__).resolve().parent
POC_DIR = PROJECT_ROOT / "outputs" / "poc_synthetic"
REAL_STATUS_PATH = PROJECT_ROOT / "outputs" / "real" / "STATUS.json"

st.set_page_config(page_title="ThermoSonar-RC Diagnostic Studio", layout="wide")


@st.cache_resource
def _load_calibrated_poc_assets() -> tuple[ThermalDiagnosticEngine, dict[str, TelemetryRun]]:
    """Build cached Split Conformal engine and representative synthetic PoC runs."""
    runs, x_df, y, _ = generate_synthetic_poc_dataset(n_per_class_per_laptop=8, seed=42)
    x_mat = x_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    idx = np.arange(len(y))
    i_tr_cal, _ = train_test_split(idx, test_size=0.25, stratify=y, random_state=42)
    i_tr, i_cal = train_test_split(i_tr_cal, test_size=0.33, stratify=y[i_tr_cal], random_state=42)

    engine = ThermalDiagnosticEngine(alpha=0.10, random_state=42)
    engine.fit(x_mat[i_tr], y[i_tr])
    engine.calibrate(x_mat[i_cal], y[i_cal])

    samples: dict[str, TelemetryRun] = {}
    for cls_name in CLASS_NAMES:
        samples[cls_name] = runs[int(np.where(y == cls_name)[0][0])]

    # Construct an extreme out-of-distribution probe sample from the Optimal baseline
    base = samples["Optimal"]
    ood_temp = base.temp_pkg_c + 4.0 * np.maximum(base.temp_pkg_c - float(np.median(base.temp_pkg_c[:30])), 0.0)
    samples["OOD_Extreme_Sample"] = TelemetryRun(
        time_s=base.time_s.copy(),
        temp_pkg_c=ood_temp,
        temp_cores_c=base.temp_cores_c.copy() if base.temp_cores_c is not None else None,
        clock_mhz=base.clock_mhz.copy(),
        power_w=base.power_w.copy(),
        cpu_load_pct=base.cpu_load_pct.copy(),
        metadata={**base.metadata, "laptop_id": "OOD_Unknown_Workstation", "data_origin": DATASET_ORIGIN_SYNTHETIC_POC},
    )
    return engine, samples


def _render_diagnosis_panel(
    run: TelemetryRun,
    feat_res: FeatureResult,
    diag: DiagnosticReport,
    title_tag: str,
    key_prefix: str,
    norm_summary: Any | None = None,
) -> None:
    """Render metric cards, conformal prediction set, 3 diagnostic plots, and HTML export."""
    sb = run_intrinsic_self_benchmark(
        run,
        feat_res,
        device_profile=norm_summary.resolved_profile if norm_summary is not None else "auto",
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Class", diag.quadrant_label if diag.status == "OOD_ALERT" else diag.predicted_class)
    c2.metric("Conformal Status", diag.status, delta=f"z_max={diag.z_max:.2f}")
    c3.metric("TIM Health (Self / PoC)", f"{sb.tim_health_self:.1f}% / {diag.tim_health_index:.1f}%")
    c4.metric("Airflow Health (Self / PoC)", f"{sb.airflow_health_self:.1f}% / {diag.airflow_health_index:.1f}%")

    set_str = ", ".join(diag.prediction_set) if diag.prediction_set else "EMPTY SET (OOD)"
    st.info(
        f"**Standalone Self-Benchmark (Zero-Dataset):** `{sb.verdict}` ({sb.composite_efficiency:.1f}%, "
        f"`{sb.power_regime}`, Cooldown 30s = `{sb.cooldown_efficiency_eta * 100.0:.1f}%`) | "
        f"**Conformal Set (α={diag.alpha:.2f}, q̂={diag.q_hat:.3f}):** `{{{set_str}}}` | "
        f"**Quadrant:** `{diag.quadrant_label}`"
    )

    if diag.warnings or feat_res.warnings:
        st.warning(" | ".join(list(feat_res.warnings) + list(diag.warnings)))

    fig_p = plot_dual_pulse_and_fit(run, feat_res)
    st.pyplot(fig_p)
    plt.close(fig_p)

    col_l, col_r = st.columns([1.25, 0.95])
    with col_l:
        fig_q = plot_quadrant_and_fisher(diag)
        st.pyplot(fig_q)
        plt.close(fig_q)
    with col_r:
        fig_h = plot_hysteresis_loop(run, feat_res)
        st.pyplot(fig_h)
        plt.close(fig_h)

    feat_df = pd.DataFrame(
        [
            {
                "Feature": fname,
                "Value": round(feat_res.features[fname], 5),
                "Fisher Share (%)": round(diag.fisher_attributions[fname]["pct"], 2),
                "Direction": diag.fisher_attributions[fname]["direction"],
                "z vs Optimal": round(diag.fisher_attributions[fname]["z_from_optimal"], 2),
            }
            for fname in FEATURE_NAMES
        ]
    )
    st.dataframe(feat_df, width="stretch", hide_index=True)

    html_payload = render_html_report(
        run, feat_res, diag, title_tag=title_tag, self_benchmark=sb, norm_summary=norm_summary
    )
    st.download_button(
        label="Download Standalone HTML Diagnostic Report",
        data=html_payload,
        file_name=f"thermosonar_{key_prefix}_report.html",
        mime="text/html",
        key=f"{key_prefix}_dl_html",
    )


def main() -> None:
    st.title("ThermoSonar-RC: Laptop Thermal Root-Cause Diagnostics")
    st.caption(
        f"Active Dual-Pulse 2-RC Impedance Identification, 4-Class Diagnosis, 2-Axis Quadrant, "
        f"and Split Conformal Prediction | Proof-of-Concept Mode: {DATASET_ORIGIN_SYNTHETIC_POC}"
    )
    st.info(
        f"**{DATASET_ORIGIN_SYNTHETIC_POC} Notice:** Pre-loaded calibration and demo profiles in this app "
        "originate strictly from the analytical 2-RC simulator (`SYNTHETIC_2RC_POC`). Real-laptop results remain "
        "strictly isolated in `outputs/real/` until real measurements are collected."
    )

    engine, poc_samples = _load_calibrated_poc_assets()

    tab_poc, tab_csv, tab_lhm, tab_repaste, tab_bench = st.tabs(
        [
            "PoC Diagnosis & 2-Axis Quadrant",
            "Upload CSV Telemetry",
            "Live LHM Probe & Guardrails",
            "Before-After Repaste",
            "Benchmarks & Real-Data Slot",
        ]
    )

    with tab_poc:
        st.subheader("Interactive PoC Diagnosis (SYNTHETIC_2RC_POC)")
        selected_profile = st.selectbox(
            "Select Synthetic PoC Thermal Profile",
            options=list(poc_samples.keys()),
            index=2,
            key="poc_profile_select",
        )
        run_poc_clicked = st.button("Run Synthetic PoC Diagnosis", key="btn_run_poc")
        if run_poc_clicked or "last_poc_profile" not in st.session_state:
            st.session_state["last_poc_profile"] = selected_profile

        active_key = st.session_state["last_poc_profile"]
        poc_run = poc_samples[active_key]
        poc_feat = extract_features(poc_run)
        poc_diag = engine.diagnose(poc_feat.vector)
        _render_diagnosis_panel(poc_run, poc_feat, poc_diag, title_tag=DATASET_ORIGIN_SYNTHETIC_POC, key_prefix="poc")

    with tab_csv:
        st.subheader("Upload HWiNFO64 / LibreHardwareMonitor Telemetry CSV")
        uploaded = st.file_uploader("Upload 90s Dual-Pulse CSV log", type=["csv"], key="csv_uploader")
        c_clk, c_prof = st.columns(2)
        clock_base = c_clk.number_input("Nominal Base Clock [MHz] (used if Power sensor is absent)", min_value=500.0, max_value=6000.0, value=2400.0, step=100.0)
        csv_dev_profile = c_prof.selectbox(
            "Device Profile Normalization",
            options=list(DEVICE_PROFILES),
            index=0,
            key="csv_device_profile",
        )
        if uploaded is not None:
            try:
                raw_bytes = uploaded.getvalue()
                csv_run = load_csv_telemetry(raw_bytes, clock_base_mhz=float(clock_base))
                norm_run, csv_feat, norm_sum = normalize_run_and_extract_features(
                    csv_run, device_profile=csv_dev_profile
                )
                csv_engine, _ = get_diagnostic_engine(device_profile=norm_sum.resolved_profile)
                csv_diag = csv_engine.diagnose(csv_feat.vector)
                if norm_sum.notes:
                    st.caption(
                        f"Normalization ({norm_sum.resolved_profile.upper()}): "
                        + " | ".join(norm_sum.notes)
                    )
                _render_diagnosis_panel(
                    norm_run,
                    csv_feat,
                    csv_diag,
                    title_tag=str(csv_run.metadata.get("data_origin", "REAL_CSV_UPLOAD")),
                    key_prefix="csv",
                    norm_summary=norm_sum,
                )
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV telemetry safely: {exc}")

    with tab_lhm:
        st.subheader("Live LibreHardwareMonitor HTTP API & Safety Guardrails")
        st.warning(
            "Safety Protocol: Place laptop strictly on a hard, flat surface (prohibit cloth/bed/mousepad). "
            "Hardware burn automatically aborts at Hard Kill-Switch 95 °C."
        )
        surface_confirmed = st.checkbox(
            "Saya mengonfirmasi laptop diletakkan pada permukaan keras & rata (bukan kain/kasur) dan Hard Kill-Switch 95 °C aktif.",
            value=False,
            key="surface_confirm_checkbox",
        )
        lhm_url = st.text_input("LHM HTTP API URL (port 8085)", value=DEFAULT_LHM_URL, key="lhm_url_input")
        if st.button("Check LHM Snapshot", key="btn_check_lhm"):
            try:
                snap = fetch_lhm_snapshot(url=lhm_url, timeout_s=0.8)
                if snap.get("available"):
                    pwr = snap.get("power_pkg_w") if snap.get("power_pkg_w") is not None else snap.get("power_w")
                    pwr_txt = f"{pwr:.1f} W" if pwr is not None else "Proxy Mode (OK)"
                    st.success(
                        f"Connected to LHM: Package={snap.get('temp_pkg_c')} °C | "
                        f"Power={pwr_txt} | Clock={snap.get('clock_mhz')} MHz"
                    )
                else:
                    st.warning(f"LibreHardwareMonitor snapshot unavailable: {snap.get('error', 'unreachable')}")
            except Exception as exc:
                st.warning(f"LibreHardwareMonitor snapshot check failed safely: {exc}")
        if not surface_confirmed:
            st.caption("Confirm hard flat surface above before running CLI `python -m src.probe` or live real-world test.")

        st.divider()
        st.markdown("**Run Automated 90s Live Real-World Test (Saves to `data/real/` & `outputs/real/`)**")
        sys_info = detect_system_info()
        lc1, lc2, lc3, lc4 = st.columns(4)
        live_lap_id = lc1.text_input("Laptop / PC ID", value=sys_info["laptop_id"], key="live_lap_id")
        live_label = lc2.selectbox("Ground-Truth Label (optional)", options=["(Unlabeled)", *CLASS_NAMES], index=0, key="live_label")
        live_amb = lc3.number_input("Ambient Temp [°C]", min_value=10.0, max_value=45.0, value=26.0, step=0.5, key="live_amb")
        live_dev_profile = lc4.selectbox("Device Profile", options=list(DEVICE_PROFILES), index=0, key="live_device_profile")

        if st.button("Start 90s Live Real-World Test", disabled=not surface_confirmed, key="btn_start_live_test"):
            try:
                prog_bar = st.progress(0, text="Starting Dual-Pulse 90s probe...")
                status_txt = st.empty()

                def _st_cb(k: int, phase: str, t_pkg: float, pwr: float | None, clk: float) -> None:
                    pwr_str = f"{pwr:.1f}W" if pwr is not None else "proxy"
                    prog_bar.progress(min(1.0, (k + 1) / 180.0), text=f"[{k+1}/180] {phase} | T={t_pkg:.1f}°C | P={pwr_str} | {clk:.0f}MHz")

                lbl_clean = "" if live_label == "(Unlabeled)" else live_label
                live_res = execute_real_world_test(
                    source="live",
                    laptop_id=live_lap_id,
                    cpu_model=sys_info["cpu_model"],
                    label=lbl_clean,
                    ambient_temp_c=float(live_amb),
                    clock_base_mhz=sys_info["clock_base_mhz"],
                    surface_confirmed=True,
                    lhm_url=lhm_url,
                    device_profile=live_dev_profile,
                    progress_cb=_st_cb,
                )
                mq = live_res.get("measurement_quality", {})
                status_txt.success(
                    f"Completed! Diagnosis: **{live_res.get('effective_diagnosis', live_res['predicted_class'])}** "
                    f"({live_res['status']}) | Quality: **{mq.get('grade', 'VALID')}** | "
                    f"TIM Health: **{live_res['tim_health_index']:.1f}%** | "
                    f"Airflow Health: **{live_res['airflow_health_index']:.1f}%** | "
                    f"HTML Report saved to `{live_res['html_report']}`"
                )
                if mq.get("grade") and mq.get("grade") != "VALID":
                    st.warning(
                        f"Kualitas Pengukuran ({mq.get('grade')}): "
                        + " | ".join(mq.get("reasons", []))
                        + f" Saran: {mq.get('recommended_next_step', '')}"
                    )
            except Exception as exc:
                st.error(f"Live real-world test could not run: {exc}")

    with tab_repaste:
        st.subheader("Paired Before–After Repaste Validation")
        c_b, c_a = st.columns(2)
        with c_b:
            before_choice = st.selectbox("Before Repaste Profile (PoC)", options=CLASS_NAMES, index=2, key="repaste_before_sel")
            before_csv = st.file_uploader("Optional Before CSV", type=["csv"], key="repaste_before_csv")
        with c_a:
            after_choice = st.selectbox("After Repaste Profile (PoC)", options=CLASS_NAMES, index=0, key="repaste_after_sel")
            after_csv = st.file_uploader("Optional After CSV", type=["csv"], key="repaste_after_csv")

        try:
            run_b = load_csv_telemetry(before_csv.getvalue()) if before_csv is not None else poc_samples[before_choice]
            run_a = load_csv_telemetry(after_csv.getvalue()) if after_csv is not None else poc_samples[after_choice]
            if (before_csv is not None) ^ (after_csv is not None):
                st.info("Only one CSV uploaded; comparing against the selected PoC reference profile for the missing side.")
            rep = engine.compare_repaste_pair(run_b, run_a)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Verdict", rep.verdict)
            m2.metric("Δ R_fast [°C/W]", f"{rep.delta_R_fast:+.4f}")
            m3.metric("Δ TIM Health", f"{rep.delta_tim_health:+.1f}%")
            m4.metric("Δ Airflow Health", f"{rep.delta_airflow_health:+.1f}%")
            st.write(f"**Conformal Transition:** `{rep.conformal_transition}` | **Improved:** `{rep.improved}`")
        except Exception as exc:
            st.error(f"Repaste comparison error: {exc}")

    with tab_bench:
        st.subheader(f"Benchmark Evaluation ({DATASET_ORIGIN_SYNTHETIC_POC}) & Real-Data Slot")
        cv_path = POC_DIR / "poc_cv_comparison.csv"
        abl_path = POC_DIR / "poc_ablation.csv"
        wil_path = POC_DIR / "poc_wilcoxon.csv"
        if cv_path.is_file():
            st.markdown("**Track A vs Track B Cross-Validation (Stratified 5-Fold & LOLO-CV)**")
            st.dataframe(pd.read_csv(cv_path), width="stretch", hide_index=True)
        if wil_path.is_file():
            st.markdown("**Wilcoxon Signed-Rank Paired Statistical Tests**")
            st.dataframe(pd.read_csv(wil_path), width="stretch", hide_index=True)
        if abl_path.is_file():
            st.markdown("**Feature Ablation (All-7, LOFO, Single-Feature)**")
            st.dataframe(pd.read_csv(abl_path), width="stretch", hide_index=True)

        fig_paths = sorted(POC_DIR.glob("fig*.png"))
        for fp in fig_paths:
            st.image(str(fp), caption=f"{fp.name} [{DATASET_ORIGIN_SYNTHETIC_POC}]", width="stretch")

        st.divider()
        st.subheader("Cross-Device TDP-Normalized Thermal Comparison")
        cmp_uploads = st.file_uploader(
            "Upload 2+ CSV logs from different laptops/PCs to compare fairly",
            type=["csv"],
            accept_multiple_files=True,
            key="multi_device_csv_uploader",
        )
        if cmp_uploads and len(cmp_uploads) >= 2:
            try:
                recs = []
                for uf in cmp_uploads:
                    r_u = load_csv_telemetry(uf.getvalue(), metadata={"laptop_id": Path(uf.name).stem})
                    nr_u, nf_u, _ = normalize_run_and_extract_features(r_u, device_profile="auto")
                    recs.append((Path(uf.name).stem, nr_u, nf_u))
                comp = compare_multi_device_runs(recs)
                st.success(f"Highest normalized thermal efficiency: **{comp['best_overall_device']}**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Rank": d["rank"],
                                "Device": d["device_id"],
                                "Regime": d["power_regime"],
                                "dP [W]": d["sustained_delta_power_w"],
                                "T_peak [°C]": d["t_peak_c"],
                                "R_fast": d["R_fast"],
                                "R_slow": d["R_slow"],
                                "Cooldown 30s": f"{d['cooldown_efficiency_eta'] * 100.0:.1f}%",
                                "TIM Self %": d["tim_health_self"],
                                "Airflow Self %": d["airflow_health_self"],
                                "Composite %": d["composite_efficiency"],
                                "Verdict": d["verdict"],
                            }
                            for d in comp["devices"]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            except Exception as exc:
                st.error(f"Could not compare uploaded devices: {exc}")

        st.markdown("**Real-Field Data Slot (`outputs/real/STATUS.json`)**")
        if REAL_STATUS_PATH.is_file():
            st.json(json.loads(REAL_STATUS_PATH.read_text(encoding="utf-8")))
        else:
            st.info("Run `python -m src.run_experiments` to initialize `outputs/real/STATUS.json`.")


if __name__ == "__main__":
    main()
