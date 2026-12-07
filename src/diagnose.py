"""Split Conformal Prediction, 2-Axis Diagnostic Quadrant, Fisher Attribution, and Repaste Validation.

Implements Milestone M2 requirement F9 (R3):
- Split Conformal Prediction (Angelopoulos & Bates, 2023) with finite-sample quantile
  correction and OOD uncertainty guard (``EMPTY_SET`` or ``z_max > 4.0`` -> ``OOD_ALERT``)
- 2-Axis Diagnostic Quadrant mapping physical parameters to ``TIM Health Index`` [0, 100]%
  and ``Airflow Health Index`` [0, 100]%
- Explainable multi-class Fisher Discriminant Ratio attribution per sample
- Paired Before-After Repaste comparison (``compare_repaste_pair``)

Zero forbidden dependencies and zero GUI/plotting imports (Windows ``spawn``-safe).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import FEATURE_NAMES, FeatureResult, extract_features
from .models import CLASS_NAMES
from .probe import TelemetryRun

CONFORMAL_STATUSES: tuple[str, ...] = ("CERTAIN", "AMBIGUOUS", "OOD_ALERT")
QUADRANT_THRESHOLD: float = 60.0

_QUADRANT_ACTIONS: dict[str, str] = {
    "Optimal": (
        "Both TIM conduction and airflow dissipation are healthy. "
        "No thermal maintenance required; retain current fan curve and TIM."
    ),
    "Airflow_Bottleneck": (
        "Heatsink/airflow path is restricted while TIM conduction remains intact. "
        "Clean radiator fins and fan blades, inspect fan curve/RPM, and ensure unobstructed intake."
    ),
    "TIM_Degraded": (
        "Die-to-heatsink TIM impedance is elevated (pump-out/dry-out signature) while airflow is adequate. "
        "Repaste CPU/GPU dies (prefer phase-change pad e.g. PTM7950 on bare-die high heat flux) and verify mounting torque."
    ),
    "Compound_Critical": (
        "Severe simultaneous TIM degradation and airflow bottleneck. "
        "Perform full heatsink/fan dust service AND bare-die repaste before sustained heavy workloads."
    ),
}


@dataclass
class DiagnosticReport:
    """Single-run conformal diagnostic output, 2-axis health quadrant, and Fisher attribution."""

    predicted_class: str
    probabilities: dict[str, float]
    prediction_set: list[str]
    status: str
    z_max: float
    q_hat: float
    alpha: float
    tim_health_index: float
    airflow_health_index: float
    quadrant_label: str
    quadrant_action: str
    fisher_attributions: dict[str, dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


@dataclass
class RepasteReport:
    """Before-After repaste paired physical & conformal diagnostic comparison."""

    before: DiagnosticReport
    after: DiagnosticReport
    before_features: dict[str, float]
    after_features: dict[str, float]
    delta_R_fast: float
    delta_R_slow: float
    delta_tau_slow: float
    delta_dT_core_norm: float
    delta_H_loop: float
    delta_S_Z3s: float
    delta_R_clock: float
    delta_tim_health: float
    delta_airflow_health: float
    conformal_transition: str
    improved: bool
    verdict: str


def _coerce_feature_matrix(X: Any) -> np.ndarray:
    """Convert DataFrame or 2D array-like into finite float64 matrix of shape (n, 7)."""
    if isinstance(X, pd.DataFrame):
        if set(FEATURE_NAMES).issubset(X.columns):
            arr = X[FEATURE_NAMES].to_numpy(dtype=np.float64)
        else:
            arr = X.to_numpy(dtype=np.float64)
    else:
        arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected feature matrix of shape (n_samples, {len(FEATURE_NAMES)}), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Feature matrix contains non-finite values (NaN or Inf).")
    return arr


def _coerce_labels(y: Any, expected_len: int) -> np.ndarray:
    """Normalize labels from str (CLASS_NAMES) or int (0..3) into CLASS_NAMES strings."""
    y_raw = list(y) if not isinstance(y, np.ndarray) else y.tolist()
    if len(y_raw) != expected_len:
        raise ValueError(f"Expected {expected_len} labels, got {len(y_raw)}.")
    out: list[str] = []
    for item in y_raw:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            idx = int(item)
            if idx < 0 or idx >= len(CLASS_NAMES):
                raise ValueError(f"Integer label {idx} out of range [0, {len(CLASS_NAMES) - 1}].")
            out.append(CLASS_NAMES[idx])
        else:
            s = str(item)
            if s.isdigit():
                idx = int(s)
                if 0 <= idx < len(CLASS_NAMES):
                    out.append(CLASS_NAMES[idx])
                    continue
            if s not in CLASS_NAMES:
                raise ValueError(f"Unknown class label {s!r}; expected one of {CLASS_NAMES}.")
            out.append(s)
    return np.asarray(out, dtype=str)


def _extract_single_sample_vector(sample: Any) -> tuple[np.ndarray, dict[str, float], list[str]]:
    """Coerce TelemetryRun, FeatureResult, Series, DataFrame(1 row), or 1D vector (7,) -> (7,)."""
    warns: list[str] = []
    if isinstance(sample, TelemetryRun):
        res = extract_features(sample)
        warns.extend(res.warnings)
        vec = np.asarray(res.vector, dtype=np.float64)
        feats = dict(res.features)
    elif isinstance(sample, FeatureResult):
        warns.extend(sample.warnings)
        vec = np.asarray(sample.vector, dtype=np.float64)
        feats = dict(sample.features)
    elif isinstance(sample, pd.Series):
        if set(FEATURE_NAMES).issubset(sample.index):
            vec = sample[FEATURE_NAMES].to_numpy(dtype=np.float64)
        else:
            vec = sample.to_numpy(dtype=np.float64)
        feats = {name: float(vec[i]) for i, name in enumerate(FEATURE_NAMES)}
    elif isinstance(sample, pd.DataFrame):
        if len(sample) != 1:
            raise ValueError(f"diagnose() expects a single sample row, got DataFrame with {len(sample)} rows.")
        mat = _coerce_feature_matrix(sample)
        vec = mat[0]
        feats = {name: float(vec[i]) for i, name in enumerate(FEATURE_NAMES)}
    else:
        vec = np.asarray(sample, dtype=np.float64).reshape(-1)
        if vec.shape != (len(FEATURE_NAMES),):
            raise ValueError(f"Expected 7-element feature vector, got shape {vec.shape}.")
        feats = {name: float(vec[i]) for i, name in enumerate(FEATURE_NAMES)}

    if vec.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(vec)):
        raise ValueError("Input feature vector must have 7 finite float values.")
    return vec, feats, warns


class ThermalDiagnosticEngine:
    """Split Conformal + 2-Axis Quadrant + Fisher Attribution thermal diagnostic engine."""

    def __init__(
        self,
        alpha: float = 0.10,
        base_estimator: Any | None = None,
        ood_z_threshold: float = 4.0,
        random_state: int = 42,
    ) -> None:
        if isinstance(alpha, bool) or not np.isfinite(alpha) or not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be strictly between 0.0 and 1.0, got {alpha!r}.")
        if isinstance(ood_z_threshold, bool) or not np.isfinite(ood_z_threshold) or float(ood_z_threshold) <= 0.0:
            raise ValueError(f"ood_z_threshold must be > 0, got {ood_z_threshold!r}.")

        self.alpha: float = float(alpha)
        self.ood_z_threshold: float = float(ood_z_threshold)
        self.random_state: int = int(random_state)
        if base_estimator is None:
            self.base_estimator = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            C=1.5,
                            gamma="scale",
                            probability=True,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )
        else:
            self.base_estimator = base_estimator

        self._is_fitted: bool = False
        self._is_calibrated: bool = False
        self.q_hat_: float = 1.0

    def _aligned_probs(self, X_mat: np.ndarray) -> np.ndarray:
        """Return probability matrix aligned to canonical ``CLASS_NAMES`` columns."""
        if hasattr(self.estimator_, "predict_proba"):
            raw_probs = np.asarray(self.estimator_.predict_proba(X_mat), dtype=np.float64)
            est_classes = [str(c) for c in self.estimator_.classes_]
        else:
            preds = self.estimator_.predict(X_mat)
            est_classes = list(self.present_classes_)
            raw_probs = np.zeros((X_mat.shape[0], len(est_classes)), dtype=np.float64)
            for i, p in enumerate(preds):
                if str(p) in est_classes:
                    raw_probs[i, est_classes.index(str(p))] = 1.0

        aligned = np.zeros((X_mat.shape[0], len(CLASS_NAMES)), dtype=np.float64)
        for j, cls_name in enumerate(est_classes):
            if cls_name in CLASS_NAMES:
                aligned[:, CLASS_NAMES.index(cls_name)] = raw_probs[:, j]
        row_sums = np.sum(aligned, axis=1, keepdims=True)
        valid_sums = row_sums > 0.0
        aligned = np.where(valid_sums, aligned / np.where(valid_sums, row_sums, 1.0), 1.0 / len(CLASS_NAMES))
        return aligned

    def fit(self, X_train: Any, y_train: Any) -> ThermalDiagnosticEngine:
        """Fit classifier, class centroids, Fisher discriminant ratios, and quadrant references."""
        X_mat = _coerce_feature_matrix(X_train)
        y_str = _coerce_labels(y_train, expected_len=X_mat.shape[0])

        self.estimator_ = clone(self.base_estimator)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
                message=r".*probability.*deprecated.*",
            )
            self.estimator_.fit(X_mat, y_str)

        self.present_classes_: list[str] = [c for c in CLASS_NAMES if c in set(y_str)]
        self.global_mean_: np.ndarray = np.mean(X_mat, axis=0)
        raw_std = np.std(X_mat, axis=0)
        self.global_scale_: np.ndarray = np.where(raw_std > 1e-6, raw_std, 1.0)
        self.zero_var_mask_: np.ndarray = raw_std <= 1e-9

        self.class_centroids_: dict[str, np.ndarray] = {}
        for cls in self.present_classes_:
            self.class_centroids_[cls] = np.mean(X_mat[y_str == cls], axis=0)

        # Global multi-class Fisher Discriminant Ratio per feature
        n_total = X_mat.shape[0]
        k_classes = max(len(self.present_classes_), 1)
        s_b = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        s_w = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        for cls in self.present_classes_:
            X_c = X_mat[y_str == cls]
            n_c = X_c.shape[0]
            mu_c = self.class_centroids_[cls]
            s_b += n_c * (mu_c - self.global_mean_) ** 2
            s_w += np.sum((X_c - mu_c) ** 2, axis=0)

        ms_b = s_b / max(k_classes - 1, 1)
        ms_w = s_w / max(n_total - k_classes, 1)
        self.fisher_ratios_: np.ndarray = np.where(
            self.zero_var_mask_, 0.0, ms_b / (ms_w + 1e-9)
        )
        raw_pool_std = np.sqrt(np.maximum(ms_w, 0.0))
        self.pooled_std_: np.ndarray = np.where(
            raw_pool_std > 1e-6, raw_pool_std, self.global_scale_
        )

        # 2-Axis Quadrant healthy & degraded reference anchors
        if "Optimal" in self.present_classes_:
            self.opt_ref_: np.ndarray = np.median(X_mat[y_str == "Optimal"], axis=0)
        else:
            opt_ref = np.percentile(X_mat, 15.0, axis=0)
            rclk_idx = FEATURE_NAMES.index("R_clock")
            opt_ref[rclk_idx] = float(np.percentile(X_mat[:, rclk_idx], 85.0))
            self.opt_ref_ = opt_ref

        tim_mask = np.isin(y_str, ["TIM_Degraded", "Compound_Critical"])
        if np.any(tim_mask):
            self.tim_bad_ref_: np.ndarray = np.median(X_mat[tim_mask], axis=0)
        else:
            self.tim_bad_ref_ = self.opt_ref_ + 2.0 * self.global_scale_

        air_mask = np.isin(y_str, ["Airflow_Bottleneck", "Compound_Critical"])
        if np.any(air_mask):
            self.air_bad_ref_: np.ndarray = np.median(X_mat[air_mask], axis=0)
        else:
            air_bad = self.opt_ref_ + 2.0 * self.global_scale_
            rclk_idx = FEATURE_NAMES.index("R_clock")
            air_bad[rclk_idx] = float(self.opt_ref_[rclk_idx] - 2.0 * self.global_scale_[rclk_idx])
            self.air_bad_ref_ = air_bad

        self._is_fitted = True
        self._is_calibrated = False
        return self

    def calibrate(self, X_cal: Any, y_cal: Any) -> ThermalDiagnosticEngine:
        """Calibrate Split Conformal quantile ``q_hat`` on held-out calibration split."""
        if not self._is_fitted:
            raise RuntimeError("ThermalDiagnosticEngine.fit() must be called before calibrate().")
        X_mat = _coerce_feature_matrix(X_cal)
        y_str = _coerce_labels(y_cal, expected_len=X_mat.shape[0])

        probs = self._aligned_probs(X_mat)
        scores = np.empty(X_mat.shape[0], dtype=np.float64)
        for i, lbl in enumerate(y_str):
            cls_idx = CLASS_NAMES.index(str(lbl))
            scores[i] = 1.0 - float(probs[i, cls_idx])

        n_cal = scores.size
        k = math.ceil((n_cal + 1) * (1.0 - self.alpha))
        if k > n_cal:
            self.q_hat_ = 1.0
        else:
            k_clamped = max(1, k)
            self.q_hat_ = float(np.sort(scores)[k_clamped - 1])

        self.n_cal_ = int(n_cal)
        cal_sets = [self._build_prediction_set(probs[i]) for i in range(n_cal)]
        self.cal_coverage_ = float(
            np.mean([str(y_str[i]) in cal_sets[i] for i in range(n_cal)])
        )
        self.cal_avg_set_size_ = float(np.mean([len(s) for s in cal_sets]))
        self._is_calibrated = True
        return self

    def _build_prediction_set(self, p_vec: np.ndarray) -> list[str]:
        """Return conformal prediction set ordered by descending class probability."""
        order = np.argsort(-p_vec)
        pred_set: list[str] = []
        for idx in order:
            nonconf = 1.0 - float(p_vec[idx])
            if nonconf <= self.q_hat_ + 1e-12:
                pred_set.append(CLASS_NAMES[int(idx)])
        return pred_set

    def _compute_z_max(self, vec: np.ndarray) -> float:
        """Minimum over training class centroids of max standardized L-inf z-distance."""
        if not self.class_centroids_:
            return float(np.max(np.abs(vec - self.global_mean_) / self.global_scale_))
        best_z = np.inf
        for mu_c in self.class_centroids_.values():
            z_c = float(np.max(np.abs(vec - mu_c) / self.global_scale_))
            if z_c < best_z:
                best_z = z_c
        return float(best_z)

    def _compute_quadrant_health(self, vec: np.ndarray) -> tuple[float, float, str, str]:
        """Compute TIM Health [0, 100], Airflow Health [0, 100], quadrant label, and action."""
        tim_weights = {"R_fast": 0.45, "S_Z3s": 0.35, "dT_core_norm": 0.20}
        tim_terms: list[tuple[float, float]] = []
        for fname, w in tim_weights.items():
            idx = FEATURE_NAMES.index(fname)
            span = float(self.tim_bad_ref_[idx] - self.opt_ref_[idx])
            if span > 1e-6:
                d_j = max(0.0, float(vec[idx] - self.opt_ref_[idx]) / span)
                tim_terms.append((w, d_j))
        if tim_terms:
            w_sum = sum(w for w, _ in tim_terms)
            d_tim = sum(w * d for w, d in tim_terms) / w_sum
        else:
            d_tim = 0.0
        tim_hi = float(np.clip(100.0 * (1.0 - 0.60 * d_tim), 0.0, 100.0))

        air_weights = {"R_slow": 0.40, "tau_slow": 0.30, "R_clock": 0.20, "H_loop": 0.10}
        air_terms: list[tuple[float, float]] = []
        for fname, w in air_weights.items():
            idx = FEATURE_NAMES.index(fname)
            if fname == "R_clock":
                span = float(self.opt_ref_[idx] - self.air_bad_ref_[idx])
                if span > 1e-6:
                    d_j = max(0.0, float(self.opt_ref_[idx] - vec[idx]) / span)
                    air_terms.append((w, d_j))
            else:
                span = float(self.air_bad_ref_[idx] - self.opt_ref_[idx])
                if span > 1e-6:
                    d_j = max(0.0, float(vec[idx] - self.opt_ref_[idx]) / span)
                    air_terms.append((w, d_j))
        if air_terms:
            w_sum = sum(w for w, _ in air_terms)
            d_air = sum(w * d for w, d in air_terms) / w_sum
        else:
            d_air = 0.0
        air_hi = float(np.clip(100.0 * (1.0 - 0.60 * d_air), 0.0, 100.0))

        tim_ok = tim_hi >= QUADRANT_THRESHOLD
        air_ok = air_hi >= QUADRANT_THRESHOLD
        if tim_ok and air_ok:
            q_label = "Optimal"
        elif tim_ok and not air_ok:
            q_label = "Airflow_Bottleneck"
        elif not tim_ok and air_ok:
            q_label = "TIM_Degraded"
        else:
            q_label = "Compound_Critical"
        return tim_hi, air_hi, q_label, _QUADRANT_ACTIONS[q_label]

    def _compute_fisher_attribution(self, vec: np.ndarray) -> dict[str, dict[str, Any]]:
        """Compute normalized Fisher attribution (%) and direction per physical feature."""
        mu_opt = self.class_centroids_.get("Optimal", self.global_mean_)
        diff_opt = vec - mu_opt
        z_opt = np.where(self.zero_var_mask_, 0.0, diff_opt / self.pooled_std_)
        raw_attr = np.sqrt(np.maximum(self.fisher_ratios_, 0.0)) * np.abs(z_opt)

        total = float(np.sum(raw_attr))
        if total <= 1e-9:
            f_sum = float(np.sum(self.fisher_ratios_))
            if f_sum > 1e-9:
                weights = self.fisher_ratios_ / f_sum
            else:
                weights = np.full(len(FEATURE_NAMES), 1.0 / len(FEATURE_NAMES), dtype=np.float64)
        else:
            weights = raw_attr / total

        pcts = 100.0 * weights
        out: dict[str, dict[str, Any]] = {}
        for j, fname in enumerate(FEATURE_NAMES):
            out[fname] = {
                "pct": float(pcts[j]),
                "direction": "+" if float(diff_opt[j]) >= 0.0 else "-",
                "fisher_ratio": float(self.fisher_ratios_[j]),
                "z_from_optimal": float(z_opt[j]),
                "value": float(vec[j]),
                "optimal_ref": float(mu_opt[j]),
            }
        return out

    def diagnose(self, sample: Any) -> DiagnosticReport:
        """Run full conformal, OOD, 2-axis quadrant, and Fisher diagnosis on one sample."""
        if not self._is_fitted or not self._is_calibrated:
            raise RuntimeError(
                "ThermalDiagnosticEngine must be fitted and calibrated before calling diagnose()."
            )

        vec, _, warns = _extract_single_sample_vector(sample)
        p_vec = self._aligned_probs(vec.reshape(1, -1))[0]
        predicted_class = CLASS_NAMES[int(np.argmax(p_vec))]
        probabilities = {cls: float(p_vec[i]) for i, cls in enumerate(CLASS_NAMES)}
        prediction_set = self._build_prediction_set(p_vec)
        z_max = self._compute_z_max(vec)

        if len(prediction_set) == 0 or z_max > self.ood_z_threshold:
            status = "OOD_ALERT"
            if z_max > self.ood_z_threshold:
                warns.append(
                    f"Out-of-distribution alert: z_max={z_max:.2f} exceeds threshold {self.ood_z_threshold:.2f}."
                )
            if len(prediction_set) == 0:
                warns.append("Empty conformal prediction set at calibrated quantile.")
        elif len(prediction_set) > 1:
            status = "AMBIGUOUS"
        else:
            status = "CERTAIN"

        tim_hi, air_hi, q_label, q_action = self._compute_quadrant_health(vec)
        fisher_attr = self._compute_fisher_attribution(vec)

        return DiagnosticReport(
            predicted_class=predicted_class,
            probabilities=probabilities,
            prediction_set=prediction_set,
            status=status,
            z_max=float(z_max),
            q_hat=float(self.q_hat_),
            alpha=float(self.alpha),
            tim_health_index=tim_hi,
            airflow_health_index=air_hi,
            quadrant_label=q_label,
            quadrant_action=q_action,
            fisher_attributions=fisher_attr,
            warnings=warns,
        )

    def evaluate_conformal(self, X_test: Any, y_test: Any) -> dict[str, Any]:
        """Evaluate empirical conformal coverage, set size, and status distribution on a test set."""
        if not self._is_fitted or not self._is_calibrated:
            raise RuntimeError("ThermalDiagnosticEngine must be fitted and calibrated first.")
        X_mat = _coerce_feature_matrix(X_test)
        y_str = _coerce_labels(y_test, expected_len=X_mat.shape[0])

        covered = 0
        set_sizes: list[int] = []
        status_counts: dict[str, int] = {s: 0 for s in CONFORMAL_STATUSES}
        for i in range(X_mat.shape[0]):
            rep = self.diagnose(X_mat[i])
            if str(y_str[i]) in rep.prediction_set:
                covered += 1
            set_sizes.append(len(rep.prediction_set))
            status_counts[rep.status] = status_counts.get(rep.status, 0) + 1

        return {
            "alpha": float(self.alpha),
            "target_coverage": float(1.0 - self.alpha),
            "q_hat": float(self.q_hat_),
            "n_cal": int(self.n_cal_),
            "n_test": int(X_mat.shape[0]),
            "cal_coverage": float(self.cal_coverage_),
            "cal_avg_set_size": float(self.cal_avg_set_size_),
            "test_coverage": float(covered / X_mat.shape[0]),
            "test_avg_set_size": float(np.mean(set_sizes)),
            "status_counts": status_counts,
        }

    def compare_repaste_pair(self, before_run: Any, after_run: Any) -> RepasteReport:
        """Compare paired Before-After thermal runs (``delta = after - before``)."""
        if not self._is_fitted or not self._is_calibrated:
            raise RuntimeError("ThermalDiagnosticEngine must be fitted and calibrated first.")

        vec_b, feats_b, _ = _extract_single_sample_vector(before_run)
        vec_a, feats_a, _ = _extract_single_sample_vector(after_run)
        diag_b = self.diagnose(vec_b)
        diag_a = self.diagnose(vec_a)

        d_r_fast = float(feats_a["R_fast"] - feats_b["R_fast"])
        d_r_slow = float(feats_a["R_slow"] - feats_b["R_slow"])
        d_tau_slow = float(feats_a["tau_slow"] - feats_b["tau_slow"])
        d_dt_core = float(feats_a["dT_core_norm"] - feats_b["dT_core_norm"])
        d_h_loop = float(feats_a["H_loop"] - feats_b["H_loop"])
        d_s_z3s = float(feats_a["S_Z3s"] - feats_b["S_Z3s"])
        d_r_clock = float(feats_a["R_clock"] - feats_b["R_clock"])

        d_tim = float(diag_a.tim_health_index - diag_b.tim_health_index)
        d_air = float(diag_a.airflow_health_index - diag_b.airflow_health_index)

        if d_tim < -5.0 or d_air < -5.0 or d_r_fast > 0.05 or d_r_slow > 0.05:
            improved = False
            verdict = "DEGRADED"
        elif d_tim > 5.0 and d_air > 5.0:
            improved = True
            verdict = "IMPROVED_COMPOUND"
        elif d_tim > 5.0 or (d_r_fast < -0.05 and d_s_z3s < 0.0):
            improved = True
            verdict = "IMPROVED_TIM"
        elif d_air > 5.0 or d_r_slow < -0.05:
            improved = True
            verdict = "IMPROVED_AIRFLOW"
        else:
            improved = False
            verdict = "UNCHANGED"

        transition = (
            f"{diag_b.predicted_class} ({diag_b.status}) -> "
            f"{diag_a.predicted_class} ({diag_a.status})"
        )

        return RepasteReport(
            before=diag_b,
            after=diag_a,
            before_features=feats_b,
            after_features=feats_a,
            delta_R_fast=d_r_fast,
            delta_R_slow=d_r_slow,
            delta_tau_slow=d_tau_slow,
            delta_dT_core_norm=d_dt_core,
            delta_H_loop=d_h_loop,
            delta_S_Z3s=d_s_z3s,
            delta_R_clock=d_r_clock,
            delta_tim_health=d_tim,
            delta_airflow_health=d_air,
            conformal_transition=transition,
            improved=improved,
            verdict=verdict,
        )
