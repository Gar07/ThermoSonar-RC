"""CLI Experiment Runner & Plot Generator for ThermoSonar-RC (Milestone M2 / F10).

Executes:
1. Synthetic 2-RC Proof-of-Concept benchmark suite (explicitly tagged
   ``SYNTHETIC_2RC_POC``, saved under ``outputs/poc_synthetic/`` with
   JSON/CSV tables and five 300 DPI PNG figures).
2. Honest real-field data ingestion check on ``data/real/metadata.csv``:
   - If absent (and not explicitly requested via ``--real-metadata``), writes
     ``outputs/real/STATUS.json`` marking the slot ready for field rerun
     without ever mixing synthetic PoC tags into ``outputs/real/``.
   - If present, ingests field CSVs via ``load_csv_telemetry`` + ``extract_features``
     and writes verified field metrics into ``outputs/real/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .device_normalization import build_calibrated_desktop_engine, normalize_run_and_extract_features
from .diagnose import ThermalDiagnosticEngine
from .features import FEATURE_NAMES, FeatureResult, extract_features
from .models import (
    CLASS_NAMES,
    DATASET_ORIGIN_SYNTHETIC_POC,
    evaluate_benchmarks,
    generate_synthetic_poc_dataset,
)
from .probe import PHASES, TelemetryRun, load_csv_telemetry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POC_DIR = PROJECT_ROOT / "outputs" / "poc_synthetic"
DEFAULT_REAL_METADATA = PROJECT_ROOT / "data" / "real" / "metadata.csv"
DEFAULT_REAL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "real"
DEFAULT_TEMPLATE_PATH = PROJECT_ROOT / "data" / "real" / "metadata_template.csv"

_CLASS_COLORS: dict[str, str] = {
    "Optimal": "#1b9e77",
    "Airflow_Bottleneck": "#d95f02",
    "TIM_Degraded": "#7570b3",
    "Compound_Critical": "#e7298a",
}


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes", "y"}


def _save_poc_csvs(
    poc_dir: Path,
    X_df: pd.DataFrame,
    bench: dict[str, Any],
) -> None:
    """Save CSV outputs in ``outputs/poc_synthetic/`` with explicit ``SYNTHETIC_2RC_POC`` tag."""
    feat_df = X_df.copy()
    feat_df["dataset_origin"] = DATASET_ORIGIN_SYNTHETIC_POC
    feat_df["data_origin"] = DATASET_ORIGIN_SYNTHETIC_POC
    feat_df.to_csv(poc_dir / "poc_features.csv", index=False)

    cv_rows: list[dict[str, Any]] = []
    for cv_type, block in (
        (f"stratified_{bench['n_splits']}fold", bench["stratified_cv"]),
        ("lolo_cv", bench["lolo_cv"].get("models", {})),
    ):
        for model_name, metrics in block.items():
            cv_rows.append(
                {
                    "dataset_origin": DATASET_ORIGIN_SYNTHETIC_POC,
                    "real_field_measured": False,
                    "cv_type": cv_type,
                    "model": model_name,
                    "track": metrics.get("track", ""),
                    "accuracy_mean": metrics["accuracy_mean"],
                    "accuracy_std": metrics["accuracy_std"],
                    "macro_f1_mean": metrics["macro_f1_mean"],
                    "macro_f1_std": metrics["macro_f1_std"],
                    "compound_critical_recall": metrics["compound_critical_recall"],
                }
            )
    pd.DataFrame(cv_rows).to_csv(poc_dir / "poc_cv_comparison.csv", index=False)

    abl_df = pd.DataFrame(bench["feature_ablation"])
    abl_df.insert(0, "dataset_origin", DATASET_ORIGIN_SYNTHETIC_POC)
    abl_df.to_csv(poc_dir / "poc_ablation.csv", index=False)

    wil_rows: list[dict[str, Any]] = []
    for comp_name, w in bench["wilcoxon_tests"].items():
        wil_rows.append(
            {
                "dataset_origin": DATASET_ORIGIN_SYNTHETIC_POC,
                "comparison": comp_name,
                "model_a": w["model_a"],
                "model_b": w["model_b"],
                "cv_type": w["cv_type"],
                "statistic": w["statistic"],
                "p_value": w["p_value"],
                "mean_diff": w["mean_diff"],
                "significant_0_05": w["significant_0_05"],
            }
        )
    pd.DataFrame(wil_rows).to_csv(poc_dir / "poc_wilcoxon.csv", index=False)


def _plot_fig1_profiles(
    poc_dir: Path,
    runs: list[TelemetryRun],
    y: np.ndarray,
) -> None:
    """Fig 1: 4-class Dual-Pulse Delta T(t) and Z_th(t) empirical vs 2-RC fit (300 DPI)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), dpi=300)
    phase_colors = ["#eef5f9", "#fde8e8", "#f4f6f8", "#fff3e0", "#eef7ee"]

    for ax in (ax1, ax2):
        for idx_p, (pname, s_idx, e_idx, _) in enumerate(PHASES):
            t_start = s_idx * 0.5
            t_end = e_idx * 0.5
            ax.axvspan(t_start, t_end, color=phase_colors[idx_p], alpha=0.55, zorder=0)

    for cls in CLASS_NAMES:
        idx = int(np.where(y == cls)[0][0])
        run = runs[idx]
        feat_res = extract_features(run)
        t0 = float(np.median(run.temp_pkg_c[:30]))
        dT = run.temp_pkg_c - t0
        color = _CLASS_COLORS[cls]
        ax1.plot(run.time_s, dT, label=cls, color=color, linewidth=1.8)
        ax2.plot(run.time_s, feat_res.z_th_emp, color=color, alpha=0.35, linewidth=1.2)
        ax2.plot(
            run.time_s,
            feat_res.fit.z_th_fit,
            color=color,
            linestyle="--",
            linewidth=1.8,
            label=f"{cls} (Rf={feat_res.fit.R_fast:.2f}, Rs={feat_res.fit.R_slow:.2f})",
        )

    ax1.set_title("Dual-Pulse 90s Thermal Rise $\\Delta T(t)$", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("$\\Delta T(t)$ [$^\\circ$C]")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, loc="upper left")

    ax2.set_title("Empirical $Z_{\\mathrm{th}}(t)$ vs Foster 2-RC Step Fit", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("$Z_{\\mathrm{th}}(t)$ [$^\\circ$C/W]")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper left")

    fig.suptitle(
        f"ThermoSonar-RC Dual-Pulse 2-RC Response Profiles [{DATASET_ORIGIN_SYNTHETIC_POC}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(poc_dir / "fig1_dual_pulse_2rc_profiles.png", dpi=300)
    plt.close(fig)


def _plot_fig2_hysteresis(
    poc_dir: Path,
    runs: list[TelemetryRun],
    y: np.ndarray,
) -> None:
    """Fig 2: 4-class normalized (P_tilde, dT_tilde) hysteresis phase loops (300 DPI)."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), dpi=300)
    for ax, cls in zip(axes.flat, CLASS_NAMES):
        idx = int(np.where(y == cls)[0][0])
        run = runs[idx]
        feat_res = extract_features(run)
        t0 = float(np.median(run.temp_pkg_c[:30]))
        p0 = float(np.median(run.power_w[:30]))
        dT = run.temp_pkg_c - t0
        dP = np.maximum(run.power_w - p0, 0.0)
        x_norm = (dP - np.min(dP)) / max(float(np.max(dP) - np.min(dP)), 1e-9)
        y_norm = (dT - np.min(dT)) / max(float(np.max(dT) - np.min(dT)), 1e-9)

        color = _CLASS_COLORS[cls]
        ax.plot(x_norm, y_norm, color=color, linewidth=1.7)
        ax.fill(x_norm, y_norm, color=color, alpha=0.16)
        ax.set_title(f"{cls} ($H_{{loop}} = {feat_res.features['H_loop']:.3f}$)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Normalized Power $\\tilde{P}$")
        ax.set_ylabel("Normalized Rise $\\widetilde{\\Delta T}$")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.25)

    fig.suptitle(
        f"Dynamic Power-Temperature Hysteresis Phase Loops [{DATASET_ORIGIN_SYNTHETIC_POC}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(poc_dir / "fig2_hysteresis_phase_loops.png", dpi=300)
    plt.close(fig)


def _plot_fig3_benchmarks(poc_dir: Path, bench: dict[str, Any]) -> None:
    """Fig 3: Track A vs Track B (5-Fold & LOLO-CV), Confusion Matrix, and Ablation (300 DPI)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=300)

    models = ["LDA", "GaussianNB", "SVM-Linear", "SVM-RBF", "StaticPeakBaseline", "DTW1NN", "MiniRocketLite"]
    short_labels = ["LDA", "GNB", "SVM-Lin", "SVM-RBF", "StaticPk", "DTW1NN", "MiniRkt"]
    strat_f1 = [bench["stratified_cv"][m]["macro_f1_mean"] for m in models]
    lolo_models = bench["lolo_cv"].get("models", {})
    lolo_f1 = [lolo_models[m]["macro_f1_mean"] if m in lolo_models else 0.0 for m in models]

    x_pos = np.arange(len(models))
    w = 0.36
    ax1.bar(x_pos - w / 2, strat_f1, width=w, label="Stratified 5-Fold", color="#2b8cbe")
    ax1.bar(x_pos + w / 2, lolo_f1, width=w, label="LOLO-CV", color="#e6550d")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(short_labels, rotation=30, ha="right", fontsize=8)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Macro-F1")
    ax1.set_title("Track A vs Track B Macro-F1", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    # Panel 2: SVM-RBF LOLO or Stratified Confusion Matrix
    cm_src = lolo_models["SVM-RBF"] if "SVM-RBF" in lolo_models else bench["stratified_cv"]["SVM-RBF"]
    cm = np.asarray(cm_src["confusion_matrix"], dtype=float)
    im = ax2.imshow(cm, cmap="Blues")
    short_cls = ["Opt", "Airflow", "TIM", "Comp"]
    ax2.set_xticks(range(len(CLASS_NAMES)))
    ax2.set_yticks(range(len(CLASS_NAMES)))
    ax2.set_xticklabels(short_cls, fontsize=8)
    ax2.set_yticklabels(short_cls, fontsize=8)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")
    ax2.set_title("SVM-RBF Confusion Matrix (LOLO-CV)", fontsize=10, fontweight="bold")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            val = int(cm[r, c])
            ax2.text(c, r, str(val), ha="center", va="center", color="white" if val > cm.max() * 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # Panel 3: LOFO Delta Macro-F1
    lofo_rows = [row for row in bench["feature_ablation"] if row["mode"] == "lofo"]
    feats = [r["feature"] for r in lofo_rows]
    deltas = [r["delta_svm_rbf_macro_f1"] for r in lofo_rows]
    y_pos = np.arange(len(feats))
    colors = ["#d95f02" if d < 0 else "#1b9e77" for d in deltas]
    ax3.barh(y_pos, deltas, color=colors)
    ax3.axvline(0.0, color="black", linewidth=0.8)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(feats, fontsize=8)
    ax3.set_xlabel("$\\Delta$ Macro-F1 when removed (LOFO)")
    ax3.set_title("Feature Ablation (SVM-RBF)", fontsize=10, fontweight="bold")
    ax3.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Benchmark Comparison, Generalization & Ablation [{DATASET_ORIGIN_SYNTHETIC_POC}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(poc_dir / "fig3_track_a_vs_b_benchmarks.png", dpi=300)
    plt.close(fig)


def _plot_fig4_quadrant(
    poc_dir: Path,
    engine: ThermalDiagnosticEngine,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Fig 4: 2-Axis Diagnostic Quadrant colored by conformal uncertainty status (300 DPI)."""
    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=300)

    status_style = {
        "CERTAIN": ("o", "#1b9e77"),
        "AMBIGUOUS": ("s", "#e6ab02"),
        "OOD_ALERT": ("^", "#d95f02"),
    }
    points: dict[str, list[tuple[float, float]]] = {s: [] for s in status_style}
    for i in range(X_test.shape[0]):
        rep = engine.diagnose(X_test[i])
        points[rep.status].append((rep.tim_health_index, rep.airflow_health_index))

    # Add synthetic OOD probe to illustrate guard
    ood_vec = np.array([25.0, 25.0, 88.0, 5.0, 0.99, 10.0, 0.10], dtype=float)
    ood_rep = engine.diagnose(ood_vec)
    points[ood_rep.status].append((ood_rep.tim_health_index, ood_rep.airflow_health_index))

    for status_name, (marker, color) in status_style.items():
        pts = points[status_name]
        if pts:
            arr = np.asarray(pts)
            ax.scatter(
                arr[:, 0],
                arr[:, 1],
                marker=marker,
                color=color,
                s=58,
                alpha=0.85,
                edgecolors="black",
                linewidths=0.5,
                label=f"{status_name} (n={len(pts)})",
            )

    ax.axvline(60.0, color="#444444", linestyle="--", linewidth=1.2)
    ax.axhline(60.0, color="#444444", linestyle="--", linewidth=1.2)
    ax.text(80.0, 92.0, "Optimal\n(Healthy)", ha="center", va="center", fontsize=9, fontweight="bold", color="#1b9e77")
    ax.text(80.0, 20.0, "Airflow_Bottleneck\n(Clean Fins)", ha="center", va="center", fontsize=9, fontweight="bold", color="#d95f02")
    ax.text(22.0, 92.0, "TIM_Degraded\n(Repaste Die)", ha="center", va="center", fontsize=9, fontweight="bold", color="#7570b3")
    ax.text(22.0, 20.0, "Compound_Critical\n(Full Service)", ha="center", va="center", fontsize=9, fontweight="bold", color="#e7298a")

    ax.set_xlim(-3.0, 103.0)
    ax.set_ylim(-3.0, 103.0)
    ax.set_xlabel("TIM Health Index [0-100%]")
    ax.set_ylabel("Airflow Health Index [0-100%]")
    ax.set_title(
        f"2-Axis Diagnostic Quadrant & Split Conformal Status [{DATASET_ORIGIN_SYNTHETIC_POC}]",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(poc_dir / "fig4_diagnostic_quadrant_conformal.png", dpi=300)
    plt.close(fig)


def _plot_fig5_fisher_repaste(
    poc_dir: Path,
    engine: ThermalDiagnosticEngine,
    repaste_dict: dict[str, Any],
) -> None:
    """Fig 5: Global Fisher Discriminant Ratio & Before-After Repaste PoC Deltas (300 DPI)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=300)

    ratios = engine.fisher_ratios_
    order = np.argsort(ratios)
    ax1.barh(
        np.arange(len(FEATURE_NAMES)),
        ratios[order],
        color="#386cb0",
    )
    ax1.set_yticks(np.arange(len(FEATURE_NAMES)))
    ax1.set_yticklabels([FEATURE_NAMES[i] for i in order], fontsize=9)
    ax1.set_xlabel("Global Fisher Discriminant Ratio $F_j$")
    ax1.set_title("Physical Feature Discriminability", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)

    metric_keys = [
        ("delta_R_fast", "$\\Delta R_{\\mathrm{fast}}$ [C/W]"),
        ("delta_S_Z3s", "$\\Delta S_{Z3s}$ [C/W/s]"),
        ("delta_tim_health", "$\\Delta$ TIM Health [%]"),
        ("delta_airflow_health", "$\\Delta$ Airflow Health [%]"),
    ]
    labels = [lbl for _, lbl in metric_keys]
    vals = [float(repaste_dict[k]) for k, _ in metric_keys]
    # Scale impedance deltas visually or plot normalized? Better: twin/direct clean bar with exact annotations
    colors = ["#1b9e77" if (i < 2 and v < 0) or (i >= 2 and v > 0) else "#d95f02" for i, v in enumerate(vals)]
    bars = ax2.bar(np.arange(len(vals)), vals, color=colors)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(np.arange(len(vals)))
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("After - Before Change")
    ax2.set_title(f"Before-After Repaste PoC ({repaste_dict['verdict']})", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    for bar, v in zip(bars, vals):
        offset = 1.2 if v >= 0 else -2.2
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + offset, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)

    fig.suptitle(
        f"Explainable Fisher Attribution & Repaste Paired Validation [{DATASET_ORIGIN_SYNTHETIC_POC}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(poc_dir / "fig5_fisher_and_repaste_validation.png", dpi=300)
    plt.close(fig)


def run_poc_experiments(
    poc_dir: Path = DEFAULT_POC_DIR,
    n_per_class: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full synthetic 2-RC PoC benchmark, conformal validation, and 300 DPI plotting."""
    poc_dir = Path(poc_dir)
    poc_dir.mkdir(parents=True, exist_ok=True)

    runs, X_df, y, laptop_ids = generate_synthetic_poc_dataset(
        n_per_class_per_laptop=int(n_per_class),
        seed=int(seed),
    )
    bench = evaluate_benchmarks(
        runs=runs,
        X_df=X_df,
        y=y,
        laptop_ids=laptop_ids,
        random_state=int(seed),
    )

    # Split Conformal evaluation (50% train, 25% cal, 25% test)
    X_mat = X_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    idx = np.arange(len(y))
    i_tr_cal, i_te = train_test_split(idx, test_size=0.25, stratify=y, random_state=int(seed))
    i_tr, i_cal = train_test_split(i_tr_cal, test_size=0.3333, stratify=y[i_tr_cal], random_state=int(seed))

    engine = ThermalDiagnosticEngine(alpha=0.10, random_state=int(seed))
    engine.fit(X_mat[i_tr], y[i_tr])
    engine.calibrate(X_mat[i_cal], y[i_cal])
    conformal_eval = engine.evaluate_conformal(X_mat[i_te], y[i_te])

    # Paired Before-After Repaste PoC demonstration (TIM_Degraded -> Optimal on same laptop profile)
    before_idx = int(np.where((y == "TIM_Degraded") & (laptop_ids == laptop_ids[0]))[0][0])
    after_idx = int(np.where((y == "Optimal") & (laptop_ids == laptop_ids[0]))[0][0])
    repaste_rep = engine.compare_repaste_pair(runs[before_idx], runs[after_idx])
    repaste_summary = {
        "dataset_origin": DATASET_ORIGIN_SYNTHETIC_POC,
        "real_field_measured": False,
        "before_class": repaste_rep.before.predicted_class,
        "after_class": repaste_rep.after.predicted_class,
        "delta_R_fast": repaste_rep.delta_R_fast,
        "delta_R_slow": repaste_rep.delta_R_slow,
        "delta_S_Z3s": repaste_rep.delta_S_Z3s,
        "delta_tim_health": repaste_rep.delta_tim_health,
        "delta_airflow_health": repaste_rep.delta_airflow_health,
        "conformal_transition": repaste_rep.conformal_transition,
        "improved": repaste_rep.improved,
        "verdict": repaste_rep.verdict,
    }

    fisher_global = {
        fname: float(engine.fisher_ratios_[j]) for j, fname in enumerate(FEATURE_NAMES)
    }

    full_summary: dict[str, Any] = {
        **bench,
        "dataset_origin": DATASET_ORIGIN_SYNTHETIC_POC,
        "data_origin": DATASET_ORIGIN_SYNTHETIC_POC,
        "real_field_measured": False,
        "seed": int(seed),
        "n_per_class_per_laptop": int(n_per_class),
        "conformal_evaluation": conformal_eval,
        "fisher_global_importance": fisher_global,
        "repaste_poc_demo": repaste_summary,
    }

    (poc_dir / "poc_benchmark_results.json").write_text(
        json.dumps(full_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _save_poc_csvs(poc_dir, X_df, bench)

    _plot_fig1_profiles(poc_dir, runs, y)
    _plot_fig2_hysteresis(poc_dir, runs, y)
    _plot_fig3_benchmarks(poc_dir, bench)
    _plot_fig4_quadrant(poc_dir, engine, X_mat[i_te], y[i_te])
    _plot_fig5_fisher_repaste(poc_dir, engine, repaste_summary)

    return full_summary


def ensure_real_pending_status(
    output_dir: Path,
    expected_metadata_path: Path = DEFAULT_REAL_METADATA,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> Path:
    """Create honest pending STATUS.json in ``outputs/real/`` without synthetic tags."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_payload = {
        "status": "PENDING_REAL_FIELD_DATA",
        "dataset_origin": "PENDING_REAL_FIELD_COLLECTION",
        "data_origin": "NONE_PENDING",
        "real_field_measured": False,
        "ready_for_field_rerun": True,
        "n_runs": 0,
        "expected_metadata_path": str(expected_metadata_path),
        "template_path": str(template_path),
        "message": (
            "No real field measurements collected yet. Populate data/real/metadata.csv "
            "from data/real/metadata_template.csv and rerun `python -m src.run_experiments`."
        ),
    }
    status_path = output_dir / "STATUS.json"
    status_path.write_text(json.dumps(status_payload, indent=2, sort_keys=True), encoding="utf-8")
    return status_path


def run_real_experiments(
    metadata_csv: str | Path,
    output_dir: str | Path = DEFAULT_REAL_OUTPUT_DIR,
    poc_engine: ThermalDiagnosticEngine | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Ingest real laptop CSV telemetry described by ``metadata.csv`` into ``outputs/real/``."""
    meta_path = Path(metadata_csv)
    out_dir = Path(output_dir)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Real metadata CSV does not exist: {meta_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(meta_path)
    if meta_df.empty:
        empty_payload = {
            "status": "EMPTY_REAL_METADATA",
            "dataset_origin": "PENDING_REAL_FIELD_COLLECTION",
            "data_origin": "NONE_EMPTY",
            "real_field_measured": False,
            "ready_for_field_rerun": True,
            "n_runs": 0,
            "metadata_path": str(meta_path),
            "message": "Metadata CSV has header only (0 rows). Add measured runs and rerun.",
        }
        (out_dir / "STATUS.json").write_text(
            json.dumps(empty_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        return empty_payload

    runs: list[TelemetryRun] = []
    feat_rows: list[dict[str, Any]] = []
    labels: list[str] = []
    laptop_ids: list[str] = []

    for _, row in meta_df.iterrows():
        raw_csv = str(row.get("csv_path", "")).strip()
        if not raw_csv:
            raise ValueError("Each row in real metadata.csv must provide a non-empty csv_path.")
        csv_file = Path(raw_csv)
        if not csv_file.is_absolute():
            csv_file = meta_path.parent / csv_file

        surf_confirmed = _parse_bool(row.get("surface_confirmed", False))
        clk_base_raw = row.get("clock_base_mhz", None)
        clk_base = (
            float(clk_base_raw)
            if clk_base_raw is not None and pd.notna(clk_base_raw) and str(clk_base_raw).strip() != ""
            else None
        )
        amb_raw = row.get("ambient_temp_c", None)
        amb_temp = (
            float(amb_raw)
            if amb_raw is not None and pd.notna(amb_raw) and str(amb_raw).strip() != ""
            else None
        )
        lap_id = str(row.get("laptop_id", "unknown_laptop"))
        cpu_model = str(row.get("cpu_model", "unknown_cpu"))
        lbl = str(row.get("label", "")).strip()

        run = load_csv_telemetry(
            csv_file,
            clock_base_mhz=clk_base,
            metadata={
                "laptop_id": lap_id,
                "cpu_model": cpu_model,
                "ambient_temp_c": amb_temp,
                "surface_confirmed": surf_confirmed,
                "data_origin": "REAL_FIELD_MEASURED",
                "dataset_origin": "REAL_FIELD_MEASURED",
                "real_field_measured": True,
                "true_label": lbl or None,
            },
        )
        norm_run, f_res, norm_sum = normalize_run_and_extract_features(run, device_profile="auto")
        f_row = dict(f_res.features)
        f_row["laptop_id"] = lap_id
        f_row["cpu_model"] = cpu_model
        f_row["device_profile"] = norm_sum.resolved_profile
        f_row["label"] = lbl
        f_row["surface_confirmed"] = surf_confirmed
        f_row["power_source"] = str(run.metadata.get("power_source", "sensor"))
        f_row["fit_rmse_c"] = float(f_res.fit.rmse_c)
        f_row["raw_fit_rmse_c"] = float(norm_sum.raw_fit_rmse_c)
        f_row["data_origin"] = "REAL_FIELD_MEASURED"
        f_row["dataset_origin"] = "REAL_FIELD_MEASURED"
        f_row["real_field_measured"] = True

        if poc_engine is not None and getattr(poc_engine, "_is_calibrated", False):
            row_engine = poc_engine
            if norm_sum.resolved_profile == "desktop" and float(getattr(poc_engine, "opt_ref_", [0.0, 0.0])[1]) > 0.23:
                row_engine = build_calibrated_desktop_engine(seed=seed)
            diag = row_engine.diagnose(f_res.vector)
            f_row["predicted_class"] = diag.predicted_class
            f_row["conformal_status"] = diag.status
            f_row["tim_health_index"] = diag.tim_health_index
            f_row["airflow_health_index"] = diag.airflow_health_index

        runs.append(norm_run)
        feat_rows.append(f_row)
        labels.append(lbl)
        laptop_ids.append(lap_id)

    real_df = pd.DataFrame(feat_rows)
    real_df.to_csv(out_dir / "real_features.csv", index=False)

    summary: dict[str, Any] = {
        "status": "COMPLETED_REAL_FIELD_RUN",
        "dataset_origin": "REAL_FIELD_MEASURED",
        "data_origin": "REAL_FIELD_MEASURED",
        "real_field_measured": True,
        "n_runs": len(runs),
        "unique_laptops": sorted(set(laptop_ids)),
    }

    valid_labels = [lbl for lbl in labels if lbl in CLASS_NAMES]
    if len(valid_labels) == len(runs) and len(set(valid_labels)) >= 2:
        _, counts = np.unique(valid_labels, return_counts=True)
        if int(np.min(counts)) >= 2:
            bench = evaluate_benchmarks(
                runs=runs,
                X_df=real_df,
                y=np.asarray(valid_labels, dtype=str),
                laptop_ids=np.asarray(laptop_ids, dtype=str),
                random_state=int(seed),
            )
            summary["benchmarks"] = bench

    (out_dir / "real_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def evaluate_real_dataset(
    metadata_csv: str | Path,
    output_dir: str | Path = DEFAULT_REAL_OUTPUT_DIR,
    poc_engine: ThermalDiagnosticEngine | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Alias for ``run_real_experiments``."""
    return run_real_experiments(
        metadata_csv=metadata_csv,
        output_dir=output_dir,
        poc_engine=poc_engine,
        seed=seed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ThermoSonar-RC Dual-Pulse 2-RC Experiment Runner (PoC + Real-Data Slot)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for PoC simulation & CV.")
    parser.add_argument("--n-per-class", type=int, default=12, help="Runs per class per laptop profile.")
    parser.add_argument("--poc-dir", type=Path, default=DEFAULT_POC_DIR, help="Output directory for synthetic PoC.")
    parser.add_argument(
        "--real-metadata",
        type=Path,
        default=None,
        help="Optional explicit path to real field metadata.csv.",
    )
    parser.add_argument(
        "--real-output-dir",
        type=Path,
        default=DEFAULT_REAL_OUTPUT_DIR,
        help="Output directory for real field results/status.",
    )
    parser.add_argument(
        "--poc-only",
        action="store_true",
        help="Skip real-metadata ingestion even if data/real/metadata.csv exists.",
    )
    args = parser.parse_args(argv)

    if args.real_metadata is not None and not args.real_metadata.is_file():
        print(f"ERROR: Real metadata file not found: {args.real_metadata}", file=sys.stderr)
        return 1

    poc_summary = run_poc_experiments(
        poc_dir=args.poc_dir,
        n_per_class=args.n_per_class,
        seed=args.seed,
    )
    print(
        f"[ThermoSonar-RC] PoC ({poc_summary['dataset_origin']}) complete: "
        f"n={poc_summary['n_samples']}, "
        f"SVM-RBF CV F1={poc_summary['stratified_cv']['SVM-RBF']['macro_f1_mean']:.3f}, "
        f"Conformal coverage={poc_summary['conformal_evaluation']['test_coverage']:.3f}"
    )

    if not args.poc_only:
        real_meta_path = args.real_metadata if args.real_metadata is not None else DEFAULT_REAL_METADATA
        if real_meta_path.is_file():
            real_summary = run_real_experiments(
                metadata_csv=real_meta_path,
                output_dir=args.real_output_dir,
                seed=args.seed,
            )
            print(f"[ThermoSonar-RC] Real-field slot status: {real_summary['status']} (n={real_summary['n_runs']})")
        else:
            status_path = ensure_real_pending_status(
                output_dir=args.real_output_dir,
                expected_metadata_path=real_meta_path,
                template_path=DEFAULT_TEMPLATE_PATH,
            )
            print(f"[ThermoSonar-RC] Real-field data pending; wrote {status_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
