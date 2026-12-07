"""4-class thermal-transient modeling, synthetic 2-RC PoC simulator, and benchmark evaluator.

Implements Milestone M2 requirements F7 and F8 (R3):
- 4-class problem schema: ``Optimal``, ``Airflow_Bottleneck``, ``TIM_Degraded``, ``Compound_Critical``
- Analytical Foster 2-RC synthetic PoC dataset generator (strictly tagged ``SYNTHETIC_2RC_POC``)
- Track A (Physics-informed 7-feature pipelines with in-fold ``StandardScaler``):
  ``LDA``, ``GaussianNB``, ``SVM-Linear``, ``SVM-RBF``
- Track B (End-to-end 180-sample time-series baselines, pure NumPy/SciPy + sklearn):
  ``StaticPeakBaseline``, ``DTW1NN``, ``MiniRocketLite`` (84 deterministic kernels)
- Stratified K-Fold CV, Leave-One-Laptop-Out (LOLO-CV), Feature Ablation,
  and Wilcoxon Signed-Rank statistical testing.

Zero forbidden dependencies (no aeon, sktime, torch, tensorflow, keras, docker, or DBs)
and zero GUI/plotting imports so Windows ``spawn`` workers stay lightweight.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import FEATURE_NAMES, extract_features, simulate_2rc_response
from .probe import DT_S, N_SAMPLES, TelemetryRun, check_baseline_lock

CLASS_NAMES: list[str] = [
    "Optimal",
    "Airflow_Bottleneck",
    "TIM_Degraded",
    "Compound_Critical",
]

DATASET_ORIGIN_SYNTHETIC_POC: str = "SYNTHETIC_2RC_POC"

LAPTOP_PROFILES: dict[str, dict[str, Any]] = {
    "Laptop_A_Ultrabook": {
        "cpu_model": "Intel Core i7-1360P (PoC Profile A)",
        "p_idle": 6.0,
        "p_load": 28.0,
        "t_ambient": 40.0,
        "clock_base": 2400.0,
        "clock_boost": 4100.0,
        "n_cores": 6,
        "r_scale": 1.12,
    },
    "Laptop_B_Gaming": {
        "cpu_model": "AMD Ryzen 7 7840HS (PoC Profile B)",
        "p_idle": 9.0,
        "p_load": 52.0,
        "t_ambient": 42.0,
        "clock_base": 3200.0,
        "clock_boost": 4700.0,
        "n_cores": 8,
        "r_scale": 0.85,
    },
    "Laptop_C_Workstation": {
        "cpu_model": "Intel Core i9-13900H (PoC Profile C)",
        "p_idle": 11.0,
        "p_load": 60.0,
        "t_ambient": 42.0,
        "clock_base": 2900.0,
        "clock_boost": 4500.0,
        "n_cores": 8,
        "r_scale": 0.72,
    },
}

CLASS_THERMAL_PRIORS: dict[str, dict[str, float]] = {
    "Optimal": {
        "r_fast": 0.22,
        "r_slow": 0.36,
        "tau_fast": 1.5,
        "tau_slow": 18.0,
        "skew_pw": 0.035,
        "clk_drop": 0.04,
        "droop": 0.03,
    },
    "Airflow_Bottleneck": {
        "r_fast": 0.25,
        "r_slow": 1.08,
        "tau_fast": 1.6,
        "tau_slow": 50.0,
        "skew_pw": 0.055,
        "clk_drop": 0.26,
        "droop": 0.22,
    },
    "TIM_Degraded": {
        "r_fast": 0.92,
        "r_slow": 0.40,
        "tau_fast": 2.7,
        "tau_slow": 22.0,
        "skew_pw": 0.185,
        "clk_drop": 0.11,
        "droop": 0.08,
    },
    "Compound_Critical": {
        "r_fast": 1.02,
        "r_slow": 1.18,
        "tau_fast": 3.0,
        "tau_slow": 56.0,
        "skew_pw": 0.210,
        "clk_drop": 0.36,
        "droop": 0.30,
    },
}


def generate_synthetic_poc_dataset(
    n_per_class_per_laptop: int = 12,
    seed: int = 42,
) -> tuple[list[TelemetryRun], pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate a multi-laptop 4-class synthetic Dual-Pulse 2-RC PoC dataset.

    Every ``TelemetryRun`` and every row of ``X_df`` is explicitly tagged with
    ``data_origin="SYNTHETIC_2RC_POC"`` and ``dataset_origin="SYNTHETIC_2RC_POC"``.
    Never label these synthetic runs as real field measurements.
    """
    if isinstance(n_per_class_per_laptop, bool) or int(n_per_class_per_laptop) <= 0:
        raise ValueError(
            f"n_per_class_per_laptop must be a positive integer, got {n_per_class_per_laptop!r}."
        )
    n_per = int(n_per_class_per_laptop)
    rng = np.random.default_rng(int(seed))
    time_s = np.arange(N_SAMPLES, dtype=np.float64) * DT_S

    runs: list[TelemetryRun] = []
    feature_rows: list[dict[str, Any]] = []
    labels: list[str] = []
    laptop_ids_list: list[str] = []

    for laptop_id, prof in LAPTOP_PROFILES.items():
        r_scale = float(prof["r_scale"])
        n_cores = int(prof["n_cores"])
        for class_name in CLASS_NAMES:
            prior = CLASS_THERMAL_PRIORS[class_name]
            for _ in range(n_per):
                r_fast = float(
                    np.clip(
                        prior["r_fast"] * r_scale * rng.normal(1.0, 0.07),
                        0.05,
                        3.5,
                    )
                )
                r_slow = float(
                    np.clip(
                        prior["r_slow"] * r_scale * rng.normal(1.0, 0.07),
                        0.08,
                        3.5,
                    )
                )
                tau_fast = float(np.clip(prior["tau_fast"] * rng.normal(1.0, 0.08), 0.6, 4.8))
                tau_slow = float(np.clip(prior["tau_slow"] * rng.normal(1.0, 0.08), 9.0, 85.0))
                p_idle = float(max(2.5, prof["p_idle"] + rng.normal(0.0, 0.3)))
                p_load = float(max(p_idle + 8.0, prof["p_load"] + rng.normal(0.0, 1.5)))
                t_ambient = float(prof["t_ambient"] + rng.normal(0.0, 0.7))
                droop = float(np.clip(prior["droop"] + rng.normal(0.0, 0.015), 0.01, 0.48))
                clk_drop = float(np.clip(prior["clk_drop"] + rng.normal(0.0, 0.02), 0.01, 0.55))
                skew_pw = float(max(0.005, prior["skew_pw"] * rng.normal(1.0, 0.09)))

                # Canonical Dual-Pulse 90s power & CPU load profiles
                cpu_load_pct = np.full(N_SAMPLES, 3.5, dtype=np.float64)
                cpu_load_pct[30:40] = 100.0
                cpu_load_pct[60:120] = 100.0

                power_w = np.full(N_SAMPLES, p_idle, dtype=np.float64)
                power_w[:30] += rng.normal(0.0, 0.10, size=30)
                power_w[30:40] = p_load + rng.normal(0.0, 0.25, size=10)
                power_w[40:60] += rng.normal(0.0, 0.12, size=20)
                power_w[60:70] = p_load + rng.normal(0.0, 0.25, size=10)
                # Realistic thermal throttling power droop during sustained Phase 3 [35, 60)s
                droop_ramp = np.linspace(0.0, droop, 50)
                power_w[70:120] = p_load * (1.0 - droop_ramp) + rng.normal(0.0, 0.30, size=50)
                power_w[120:180] += rng.normal(0.0, 0.12, size=60)
                power_w = np.maximum(power_w, 1.0)

                dP = np.maximum(power_w - p_idle, 0.0)
                dT = simulate_2rc_response(
                    dP,
                    R_fast=r_fast,
                    R_slow=r_slow,
                    tau_fast=tau_fast,
                    tau_slow=tau_slow,
                    dt_s=DT_S,
                )
                temp_pkg_c = t_ambient + dT + rng.normal(0.0, 0.10, size=N_SAMPLES)

                # Clock trajectory with boost and thermal throttling droop
                clock_mhz = np.full(N_SAMPLES, float(prof["clock_base"]) * 0.65, dtype=np.float64)
                clock_boost = float(prof["clock_boost"])
                clock_mhz[30:40] = clock_boost + rng.normal(0.0, 18.0, size=10)
                clock_mhz[60:70] = clock_boost + rng.normal(0.0, 18.0, size=10)
                clk_ramp = np.linspace(0.0, clk_drop, 50)
                clock_mhz[70:120] = clock_boost * (1.0 - clk_ramp) + rng.normal(0.0, 20.0, size=50)
                clock_mhz[120:180] = float(prof["clock_base"]) * 0.70 + rng.normal(0.0, 15.0, size=60)
                clock_mhz = np.maximum(clock_mhz, 400.0)

                # Power-scaled per-core spatial thermal skew so dT_core_norm stays hardware-agnostic
                dP_sust = max(float(np.median(dP[70:120])), 1.0)
                skew_c = skew_pw * dP_sust
                core_offsets = np.linspace(-0.5 * skew_c, 0.5 * skew_c, n_cores)
                load_mask = np.zeros(N_SAMPLES, dtype=np.float64)
                load_mask[30:40] = 0.70
                load_mask[60:120] = 1.00
                temp_cores_c = (
                    temp_pkg_c[:, None]
                    + load_mask[:, None] * core_offsets[None, :]
                    + rng.normal(0.0, 0.06, size=(N_SAMPLES, n_cores))
                )

                baseline_locked, baseline_sigma_c = check_baseline_lock(temp_pkg_c[:30])

                run = TelemetryRun(
                    time_s=time_s.copy(),
                    temp_pkg_c=temp_pkg_c,
                    temp_cores_c=temp_cores_c,
                    clock_mhz=clock_mhz,
                    power_w=power_w,
                    cpu_load_pct=cpu_load_pct,
                    metadata={
                        "laptop_id": laptop_id,
                        "cpu_model": str(prof["cpu_model"]),
                        "ambient_temp_c": t_ambient,
                        "surface_confirmed": True,
                        "baseline_sigma_c": float(baseline_sigma_c),
                        "baseline_locked": bool(baseline_locked),
                        "power_source": "synthetic",
                        "aborted_kill_switch": False,
                        "kill_switch_time_s": None,
                        "data_origin": DATASET_ORIGIN_SYNTHETIC_POC,
                        "dataset_origin": DATASET_ORIGIN_SYNTHETIC_POC,
                        "real_field_measured": False,
                        "true_label": class_name,
                        "true_2rc_params": {
                            "R_fast": r_fast,
                            "R_slow": r_slow,
                            "tau_fast": tau_fast,
                            "tau_slow": tau_slow,
                        },
                    },
                )
                feat_res = extract_features(run)
                row = dict(feat_res.features)
                row["laptop_id"] = laptop_id
                row["cpu_model"] = str(prof["cpu_model"])
                row["label"] = class_name
                row["fit_rmse_c"] = float(feat_res.fit.rmse_c)
                row["fit_tau_fast"] = float(feat_res.fit.tau_fast)
                row["fit_success"] = bool(feat_res.fit.success)
                row["dataset_origin"] = DATASET_ORIGIN_SYNTHETIC_POC
                row["data_origin"] = DATASET_ORIGIN_SYNTHETIC_POC
                row["power_source"] = "synthetic"
                row["real_field_measured"] = False

                runs.append(run)
                feature_rows.append(row)
                labels.append(class_name)
                laptop_ids_list.append(laptop_id)

    X_df = pd.DataFrame(feature_rows)
    y = np.asarray(labels, dtype=str)
    laptop_ids = np.asarray(laptop_ids_list, dtype=str)
    return runs, X_df, y, laptop_ids


def build_track_a_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Build Track A physics-feature classifiers with in-fold ``StandardScaler``."""
    rs = int(random_state)
    return {
        "LDA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ]
        ),
        "GaussianNB": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]
        ),
        "SVM-Linear": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="linear", C=1.0, probability=True, random_state=rs)),
            ]
        ),
        "SVM-RBF": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=rs)),
            ]
        ),
    }


def _validate_curve_matrix(X: Any, expected_timesteps: int | None = None) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected 2D non-empty curve matrix (n_samples, n_timesteps), got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Curve matrix contains non-finite values (NaN or Inf).")
    if expected_timesteps is not None and arr.shape[1] != expected_timesteps:
        raise ValueError(
            f"Expected {expected_timesteps} timesteps per curve, got {arr.shape[1]}."
        )
    return arr


class StaticPeakBaseline(BaseEstimator, ClassifierMixin):
    """Track B baseline using static summary statistics of the thermal curve."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = int(random_state)

    @staticmethod
    def _extract_static(X: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                np.max(X, axis=1),
                np.percentile(X, 95.0, axis=1),
                np.mean(X, axis=1),
                np.std(X, axis=1),
            ]
        )

    def fit(self, X: Any, y: Any) -> StaticPeakBaseline:
        X_arr = _validate_curve_matrix(X)
        y_arr = np.asarray(y)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")
        self.n_timesteps_ = int(X_arr.shape[1])
        self.classes_ = np.unique(y_arr)
        feats = self._extract_static(X_arr)
        if len(self.classes_) < 2:
            self._single_class = self.classes_[0]
            self.pipeline_ = None
        else:
            self._single_class = None
            self.pipeline_ = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=self.random_state)),
                ]
            )
            self.pipeline_.fit(feats, y_arr)
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "n_timesteps_"):
            raise RuntimeError("StaticPeakBaseline must be fitted before calling predict().")
        X_arr = _validate_curve_matrix(X, expected_timesteps=self.n_timesteps_)
        if self._single_class is not None:
            return np.full(X_arr.shape[0], self._single_class)
        return self.pipeline_.predict(self._extract_static(X_arr))

    def predict_proba(self, X: Any) -> np.ndarray:
        if not hasattr(self, "n_timesteps_"):
            raise RuntimeError("StaticPeakBaseline must be fitted before calling predict_proba().")
        X_arr = _validate_curve_matrix(X, expected_timesteps=self.n_timesteps_)
        if self._single_class is not None:
            return np.ones((X_arr.shape[0], 1), dtype=np.float64)
        return self.pipeline_.predict_proba(self._extract_static(X_arr))


class DTW1NN(BaseEstimator, ClassifierMixin):
    """Track B 1-Nearest-Neighbor classifier using exact Sakoe-Chiba constrained DTW."""

    def __init__(self, window_ratio: float = 0.10, normalize: bool = False) -> None:
        self.window_ratio = float(window_ratio)
        self.normalize = bool(normalize)

    @staticmethod
    def _z_norm(X: np.ndarray) -> np.ndarray:
        mu = np.mean(X, axis=1, keepdims=True)
        sd = np.std(X, axis=1, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        return (X - mu) / sd

    def fit(self, X: Any, y: Any) -> DTW1NN:
        X_arr = _validate_curve_matrix(X)
        y_arr = np.asarray(y)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")
        self.n_timesteps_ = int(X_arr.shape[1])
        self.classes_ = np.unique(y_arr)
        self.X_train_ = self._z_norm(X_arr) if self.normalize else X_arr.copy()
        self.y_train_ = y_arr.copy()
        return self

    def _dtw_distance_matrix(self, X_query: np.ndarray) -> np.ndarray:
        """Compute exact Sakoe-Chiba banded squared-error DTW via rolling anti-diagonals."""
        nq, T = X_query.shape
        nt = self.X_train_.shape[0]
        if T == 1:
            return np.abs(X_query[:, None, 0] - self.X_train_[None, :, 0])

        w = max(1, min(T - 1, int(round(self.window_ratio * T))))
        band_width = 2 * w + 1
        dists = np.empty((nq, nt), dtype=np.float64)

        chunk_size = 16
        for start in range(0, nq, chunk_size):
            end = min(nq, start + chunk_size)
            Q = X_query[start:end]  # (nc, T)
            nc = Q.shape[0]

            # Rolling anti-diagonal buffers indexed by (i - j + w) + 1 in [1 .. 2w+1]
            dp_prev2 = np.full((nc, nt, band_width + 2), np.inf, dtype=np.float64)
            dp_prev1 = np.full((nc, nt, band_width + 2), np.inf, dtype=np.float64)

            # Anti-diagonal s = i + j = 2 (i=1, j=1 -> offset d = 0 -> slot w+1)
            diff0 = Q[:, None, 0] - self.X_train_[None, :, 0]
            dp_prev1[:, :, w + 1] = diff0 * diff0

            for s in range(3, 2 * T + 1):
                dp_curr = np.full((nc, nt, band_width + 2), np.inf, dtype=np.float64)
                # Tight valid bounds for i in [1..T], j = s - i in [1..T], |i - j| <= w
                i_min = max(1, s - T, (s - w + 1) // 2)
                i_max = min(T, s - 1, (s + w) // 2)
                for i in range(i_min, i_max + 1):
                    j = s - i
                    slot = (i - j) + w + 1
                    # Predecessors:
                    # (i-1, j-1) -> s-2, offset (i-j) -> same slot in dp_prev2
                    # (i-1, j)   -> s-1, offset (i-j-1) -> slot - 1 in dp_prev1
                    # (i,   j-1) -> s-1, offset (i-j+1) -> slot + 1 in dp_prev1
                    best_prev = np.minimum(
                        dp_prev2[:, :, slot],
                        np.minimum(dp_prev1[:, :, slot - 1], dp_prev1[:, :, slot + 1]),
                    )
                    diff = Q[:, None, i - 1] - self.X_train_[None, :, j - 1]
                    dp_curr[:, :, slot] = diff * diff + best_prev
                dp_prev2 = dp_prev1
                dp_prev1 = dp_curr

            dists[start:end] = np.sqrt(np.maximum(dp_prev1[:, :, w + 1], 0.0))
        return dists

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "X_train_"):
            raise RuntimeError("DTW1NN must be fitted before calling predict().")
        X_arr = _validate_curve_matrix(X, expected_timesteps=self.n_timesteps_)
        X_q = self._z_norm(X_arr) if self.normalize else X_arr
        dists = self._dtw_distance_matrix(X_q)
        nn_idx = np.argmin(dists, axis=1)
        return self.y_train_[nn_idx]


def _build_84_minirocket_indices() -> tuple[np.ndarray, ...]:
    """Return the exact 84 deterministic length-9 MiniRocket kernel +2 index triplets."""
    return tuple(combinations(range(9), 3))


_MINIROCKET_84_TRIPLETS: tuple[tuple[int, int, int], ...] = _build_84_minirocket_indices()


class MiniRocketLite(BaseEstimator, ClassifierMixin):
    """Pure-NumPy MiniRocket-style transform (84 deterministic length-9 kernels) + RidgeClassifierCV.

    Uses the 84 deterministic ``{-1, +2}`` length-9 kernels from Dempster et al. (2021)
    across multi-scale dilations, with PPV biases calibrated strictly on the training fold.
    """

    def __init__(
        self,
        num_dilations: int = 5,
        quantiles: tuple[float, ...] = (0.25, 0.75),
        random_state: int = 42,
    ) -> None:
        self.num_dilations = int(num_dilations)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.random_state = int(random_state)

    def _select_dilations(self, T: int) -> list[int]:
        max_d = max(1, (T - 1) // 8)
        if max_d <= 1 or self.num_dilations <= 1:
            return [1]
        grid = np.geomspace(1.0, float(max_d), num=self.num_dilations)
        dilations = sorted({max(1, int(round(v))) for v in grid})
        return dilations

    @staticmethod
    def _convolve_dilation(X: np.ndarray, d: int) -> np.ndarray:
        """Compute all 84 kernel responses for dilation ``d`` -> shape (n_samples, 84, T_valid)."""
        n_samples, T = X.shape
        span = 8 * d + 1
        if T < span:
            pad_total = span - T
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            X_work = np.pad(X, ((0, 0), (pad_left, pad_right)), mode="edge")
        else:
            # Pad half-span on each side to preserve boundary transients cleanly
            pad_each = (span - 1) // 2
            X_work = np.pad(X, ((0, 0), (pad_each, pad_each)), mode="edge")

        L = X_work.shape[1] - 8 * d
        # Build shifted views: shape (9, n_samples, L)
        slices = [X_work[:, m * d : m * d + L] for m in range(9)]
        total_sum = slices[0].copy()
        for m in range(1, 9):
            total_sum += slices[m]

        out = np.empty((n_samples, 84, L), dtype=np.float64)
        for k_idx, (i0, i1, i2) in enumerate(_MINIROCKET_84_TRIPLETS):
            out[:, k_idx, :] = 3.0 * (slices[i0] + slices[i1] + slices[i2]) - total_sum
        return out

    def fit(self, X: Any, y: Any) -> MiniRocketLite:
        X_arr = _validate_curve_matrix(X)
        y_arr = np.asarray(y)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")

        self.n_timesteps_ = int(X_arr.shape[1])
        self.classes_ = np.unique(y_arr)
        self.dilations_ = self._select_dilations(self.n_timesteps_)
        self.biases_: list[np.ndarray] = []

        ppv_blocks: list[np.ndarray] = []
        q_arr = np.asarray(self.quantiles, dtype=np.float64)

        for d in self.dilations_:
            resp = self._convolve_dilation(X_arr, d)  # (n, 84, L)
            # Training-fold quantile biases per kernel: shape (84, n_quantiles)
            biases_d = np.empty((84, len(q_arr)), dtype=np.float64)
            for k_idx in range(84):
                biases_d[k_idx, :] = np.quantile(resp[:, k_idx, :], q_arr)
            self.biases_.append(biases_d)

            # PPV features: (n, 84, n_quantiles) -> (n, 84 * n_quantiles)
            ppv_d = np.mean(resp[:, :, :, None] > biases_d[None, :, None, :], axis=2)
            ppv_blocks.append(ppv_d.reshape(X_arr.shape[0], -1))

        X_ppv = np.hstack(ppv_blocks)
        if len(self.classes_) < 2:
            self._single_class = self.classes_[0]
            self.classifier_ = None
        else:
            self._single_class = None
            self.classifier_ = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", RidgeClassifierCV(alphas=np.logspace(-3, 3, 13))),
                ]
            )
            self.classifier_.fit(X_ppv, y_arr)
        return self

    def transform(self, X: Any) -> np.ndarray:
        if not hasattr(self, "n_timesteps_"):
            raise RuntimeError("MiniRocketLite must be fitted before calling transform().")
        X_arr = _validate_curve_matrix(X, expected_timesteps=self.n_timesteps_)
        ppv_blocks: list[np.ndarray] = []
        for d, biases_d in zip(self.dilations_, self.biases_):
            resp = self._convolve_dilation(X_arr, d)
            ppv_d = np.mean(resp[:, :, :, None] > biases_d[None, :, None, :], axis=2)
            ppv_blocks.append(ppv_d.reshape(X_arr.shape[0], -1))
        return np.hstack(ppv_blocks)

    def predict(self, X: Any) -> np.ndarray:
        X_ppv = self.transform(X)
        if self._single_class is not None:
            return np.full(X_ppv.shape[0], self._single_class)
        return self.classifier_.predict(X_ppv)


def _safe_wilcoxon(scores_a: np.ndarray, scores_b: np.ndarray) -> dict[str, Any]:
    """Wilcoxon signed-rank test guarded against all-zero differences and NaN."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diffs = a - b
    mean_diff = float(np.mean(diffs)) if diffs.size else 0.0
    if diffs.size == 0 or np.allclose(diffs, 0.0, atol=1e-12):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": 0.0,
            "n_pairs": int(diffs.size),
            "significant_0_05": False,
            "all_zero_diff": True,
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    stat = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return {
        "statistic": stat,
        "p_value": pval,
        "mean_diff": mean_diff,
        "n_pairs": int(diffs.size),
        "significant_0_05": bool(pval < 0.05),
        "all_zero_diff": False,
    }


def _compute_metrics_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fold_accs: list[float],
    fold_f1s: list[float],
    class_labels: list[str],
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    recalls = recall_score(y_true, y_pred, labels=class_labels, average=None, zero_division=0)
    per_class_recall = {cls: float(recalls[i]) for i, cls in enumerate(class_labels)}
    return {
        "accuracy_mean": float(np.mean(fold_accs)) if fold_accs else 0.0,
        "accuracy_std": float(np.std(fold_accs, ddof=0)) if fold_accs else 0.0,
        "macro_f1_mean": float(np.mean(fold_f1s)) if fold_f1s else 0.0,
        "macro_f1_std": float(np.std(fold_f1s, ddof=0)) if fold_f1s else 0.0,
        "overall_accuracy": float(accuracy_score(y_true, y_pred)),
        "overall_macro_f1": float(f1_score(y_true, y_pred, labels=class_labels, average="macro", zero_division=0)),
        "compound_critical_recall": float(per_class_recall.get("Compound_Critical", 0.0)),
        "per_class_recall": per_class_recall,
        "fold_accuracies": [float(v) for v in fold_accs],
        "fold_macro_f1": [float(v) for v in fold_f1s],
        "confusion_matrix": cm.tolist(),
        "labels": list(class_labels),
    }


def _make_track_b_model(name: str, random_state: int) -> BaseEstimator:
    if name == "StaticPeakBaseline":
        return StaticPeakBaseline(random_state=random_state)
    if name == "DTW1NN":
        return DTW1NN(window_ratio=0.10, normalize=False)
    if name == "MiniRocketLite":
        return MiniRocketLite(random_state=random_state)
    raise ValueError(f"Unknown Track B model: {name!r}")


def _extract_curve_matrix_from_runs(runs: list[TelemetryRun]) -> np.ndarray:
    curves: list[np.ndarray] = []
    for run in runs:
        t = np.asarray(run.temp_pkg_c, dtype=np.float64).copy()
        finite_mask = np.isfinite(t)
        if not np.all(finite_mask):
            idx = np.arange(t.size)
            if np.any(finite_mask):
                t = np.interp(idx, idx[finite_mask], t[finite_mask])
            else:
                t = np.zeros(t.size, dtype=np.float64)
        base = float(np.median(t[: min(30, t.size)]))
        curves.append(t - base)
    return np.vstack(curves)


def evaluate_benchmarks(
    runs: list[TelemetryRun],
    X_df: pd.DataFrame,
    y: Any,
    laptop_ids: Any = None,
    random_state: int = 42,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run deterministic Stratified K-Fold CV, LOLO-CV, Feature Ablation, and Wilcoxon tests.

    Produces JSON-serializable, byte-identical output for equal ``random_state``.
    """
    n_samples = len(runs)
    y_arr = np.asarray([str(v) for v in y], dtype=str)
    if len(X_df) != n_samples or y_arr.shape[0] != n_samples:
        raise ValueError(
            f"Mismatched lengths: runs={n_samples}, X_df={len(X_df)}, y={y_arr.shape[0]}."
        )
    if laptop_ids is None:
        if "laptop_id" in X_df.columns:
            laptop_arr = X_df["laptop_id"].astype(str).to_numpy()
        else:
            laptop_arr = np.asarray(
                [str(r.metadata.get("laptop_id", "unknown_laptop")) for r in runs], dtype=str
            )
    else:
        laptop_arr = np.asarray([str(v) for v in laptop_ids], dtype=str)
        if laptop_arr.shape[0] != n_samples:
            raise ValueError(
                f"Mismatched laptop_ids length: laptop_ids={laptop_arr.shape[0]}, runs={n_samples}."
            )

    if not set(FEATURE_NAMES).issubset(X_df.columns):
        missing = sorted(set(FEATURE_NAMES) - set(X_df.columns))
        raise ValueError(f"X_df missing required feature columns: {missing}")

    X_feat = X_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(X_feat)):
        raise ValueError("X_df feature matrix contains non-finite values.")

    curves = _extract_curve_matrix_from_runs(runs)
    rs = int(random_state)

    # Determine honest dataset origin without ever fabricating real_laptop
    if "dataset_origin" in X_df.columns and len(X_df) > 0:
        dataset_origin = str(X_df["dataset_origin"].iloc[0])
    elif "data_origin" in X_df.columns and len(X_df) > 0:
        dataset_origin = str(X_df["data_origin"].iloc[0])
    elif runs:
        dataset_origin = str(runs[0].metadata.get("data_origin", "UNKNOWN"))
    else:
        dataset_origin = "UNKNOWN"

    unique_classes, counts = np.unique(y_arr, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError("At least 2 target classes are required for benchmark evaluation.")
    min_class_count = int(np.min(counts))
    if min_class_count < 2:
        raise ValueError("Each class must have at least 2 samples for cross-validation.")

    effective_splits = max(2, min(int(n_splits), min_class_count))
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=rs)
    cv_splits = list(skf.split(X_feat, y_arr))

    present_labels = [c for c in CLASS_NAMES if c in set(unique_classes)]
    if not present_labels:
        present_labels = sorted(unique_classes.tolist())

    track_a_names = ["LDA", "GaussianNB", "SVM-Linear", "SVM-RBF"]
    track_b_names = ["StaticPeakBaseline", "DTW1NN", "MiniRocketLite"]

    # 1. Stratified K-Fold CV across all 7 models
    stratified_results: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mname in track_a_names:
            oof = np.empty(n_samples, dtype=object)
            fold_accs: list[float] = []
            fold_f1s: list[float] = []
            for tr_idx, te_idx in cv_splits:
                pipe = build_track_a_models(random_state=rs)[mname]
                pipe.fit(X_feat[tr_idx], y_arr[tr_idx])
                preds = pipe.predict(X_feat[te_idx])
                oof[te_idx] = preds
                fold_accs.append(float(accuracy_score(y_arr[te_idx], preds)))
                fold_f1s.append(
                    float(f1_score(y_arr[te_idx], preds, labels=present_labels, average="macro", zero_division=0))
                )
            res_entry = _compute_metrics_summary(y_arr, oof.astype(str), fold_accs, fold_f1s, present_labels)
            res_entry["track"] = "Track_A_Physics_2RC"
            stratified_results[mname] = res_entry

        for mname in track_b_names:
            oof = np.empty(n_samples, dtype=object)
            fold_accs = []
            fold_f1s = []
            for tr_idx, te_idx in cv_splits:
                clf = _make_track_b_model(mname, random_state=rs)
                clf.fit(curves[tr_idx], y_arr[tr_idx])
                preds = clf.predict(curves[te_idx])
                oof[te_idx] = preds
                fold_accs.append(float(accuracy_score(y_arr[te_idx], preds)))
                fold_f1s.append(
                    float(f1_score(y_arr[te_idx], preds, labels=present_labels, average="macro", zero_division=0))
                )
            res_entry = _compute_metrics_summary(y_arr, oof.astype(str), fold_accs, fold_f1s, present_labels)
            res_entry["track"] = "Track_B_TimeSeries"
            stratified_results[mname] = res_entry

    # 2. Leave-One-Laptop-Out (LOLO-CV)
    unique_laptops = sorted(np.unique(laptop_arr).tolist())
    if len(unique_laptops) < 2:
        lolo_cv: dict[str, Any] = {
            "status": "skipped_insufficient_groups",
            "n_groups": len(unique_laptops),
            "reason": "Leave-One-Laptop-Out CV requires at least 2 distinct laptop_id groups.",
            "models": {},
        }
    else:
        logo = LeaveOneGroupOut()
        lolo_splits = list(logo.split(X_feat, y_arr, groups=laptop_arr))
        lolo_models: dict[str, Any] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for mname in track_a_names:
                oof = np.empty(n_samples, dtype=object)
                fold_accs = []
                fold_f1s = []
                per_laptop: dict[str, dict[str, float]] = {}
                for tr_idx, te_idx in lolo_splits:
                    grp = str(laptop_arr[te_idx[0]])
                    pipe = build_track_a_models(random_state=rs)[mname]
                    pipe.fit(X_feat[tr_idx], y_arr[tr_idx])
                    preds = pipe.predict(X_feat[te_idx])
                    oof[te_idx] = preds
                    acc = float(accuracy_score(y_arr[te_idx], preds))
                    f1 = float(f1_score(y_arr[te_idx], preds, labels=present_labels, average="macro", zero_division=0))
                    fold_accs.append(acc)
                    fold_f1s.append(f1)
                    per_laptop[grp] = {"accuracy": acc, "macro_f1": f1, "n_samples": int(len(te_idx))}
                entry = _compute_metrics_summary(y_arr, oof.astype(str), fold_accs, fold_f1s, present_labels)
                entry["track"] = "Track_A_Physics_2RC"
                entry["per_laptop"] = per_laptop
                lolo_models[mname] = entry

            for mname in track_b_names:
                oof = np.empty(n_samples, dtype=object)
                fold_accs = []
                fold_f1s = []
                per_laptop = {}
                for tr_idx, te_idx in lolo_splits:
                    grp = str(laptop_arr[te_idx[0]])
                    clf = _make_track_b_model(mname, random_state=rs)
                    clf.fit(curves[tr_idx], y_arr[tr_idx])
                    preds = clf.predict(curves[te_idx])
                    oof[te_idx] = preds
                    acc = float(accuracy_score(y_arr[te_idx], preds))
                    f1 = float(f1_score(y_arr[te_idx], preds, labels=present_labels, average="macro", zero_division=0))
                    fold_accs.append(acc)
                    fold_f1s.append(f1)
                    per_laptop[grp] = {"accuracy": acc, "macro_f1": f1, "n_samples": int(len(te_idx))}
                entry = _compute_metrics_summary(y_arr, oof.astype(str), fold_accs, fold_f1s, present_labels)
                entry["track"] = "Track_B_TimeSeries"
                entry["per_laptop"] = per_laptop
                lolo_models[mname] = entry

        lolo_cv = {
            "status": "completed",
            "n_groups": len(unique_laptops),
            "laptop_ids": unique_laptops,
            "models": lolo_models,
        }

    # 3. Feature Ablation (All-7, Leave-One-Feature-Out, Single-Feature-Only)
    ablation_rows: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        def _eval_subset(col_indices: list[int], model_key: str) -> tuple[float, float]:
            X_sub = X_feat[:, col_indices]
            accs: list[float] = []
            f1s: list[float] = []
            for tr_idx, te_idx in cv_splits:
                pipe = build_track_a_models(random_state=rs)[model_key]
                pipe.fit(X_sub[tr_idx], y_arr[tr_idx])
                preds = pipe.predict(X_sub[te_idx])
                accs.append(float(accuracy_score(y_arr[te_idx], preds)))
                f1s.append(
                    float(f1_score(y_arr[te_idx], preds, labels=present_labels, average="macro", zero_division=0))
                )
            return float(np.mean(accs)), float(np.mean(f1s))

        base_svm_acc, base_svm_f1 = _eval_subset(list(range(len(FEATURE_NAMES))), "SVM-RBF")
        base_lda_acc, base_lda_f1 = _eval_subset(list(range(len(FEATURE_NAMES))), "LDA")
        ablation_rows.append(
            {
                "mode": "all_7",
                "feature": "ALL_7",
                "svm_rbf_accuracy": base_svm_acc,
                "svm_rbf_macro_f1": base_svm_f1,
                "delta_svm_rbf_macro_f1": 0.0,
                "lda_accuracy": base_lda_acc,
                "lda_macro_f1": base_lda_f1,
                "delta_lda_macro_f1": 0.0,
            }
        )
        for j, feat_name in enumerate(FEATURE_NAMES):
            keep = [idx for idx in range(len(FEATURE_NAMES)) if idx != j]
            s_acc, s_f1 = _eval_subset(keep, "SVM-RBF")
            l_acc, l_f1 = _eval_subset(keep, "LDA")
            ablation_rows.append(
                {
                    "mode": "lofo",
                    "feature": feat_name,
                    "svm_rbf_accuracy": s_acc,
                    "svm_rbf_macro_f1": s_f1,
                    "delta_svm_rbf_macro_f1": float(s_f1 - base_svm_f1),
                    "lda_accuracy": l_acc,
                    "lda_macro_f1": l_f1,
                    "delta_lda_macro_f1": float(l_f1 - base_lda_f1),
                }
            )
        for j, feat_name in enumerate(FEATURE_NAMES):
            s_acc, s_f1 = _eval_subset([j], "SVM-RBF")
            l_acc, l_f1 = _eval_subset([j], "LDA")
            ablation_rows.append(
                {
                    "mode": "single_feature",
                    "feature": feat_name,
                    "svm_rbf_accuracy": s_acc,
                    "svm_rbf_macro_f1": s_f1,
                    "delta_svm_rbf_macro_f1": float(s_f1 - base_svm_f1),
                    "lda_accuracy": l_acc,
                    "lda_macro_f1": l_f1,
                    "delta_lda_macro_f1": float(l_f1 - base_lda_f1),
                }
            )

    # 4. Wilcoxon Signed-Rank Tests across paired fold accuracies
    comparison_pairs = [
        ("SVM-RBF", "StaticPeakBaseline"),
        ("SVM-RBF", "DTW1NN"),
        ("SVM-RBF", "MiniRocketLite"),
        ("LDA", "StaticPeakBaseline"),
        ("LDA", "DTW1NN"),
        ("LDA", "MiniRocketLite"),
        ("MiniRocketLite", "StaticPeakBaseline"),
        ("SVM-RBF", "LDA"),
    ]
    wilcoxon_tests: dict[str, Any] = {}
    for m_a, m_b in comparison_pairs:
        key = f"{m_a}_vs_{m_b}"
        accs_a = stratified_results[m_a]["fold_accuracies"]
        accs_b = stratified_results[m_b]["fold_accuracies"]
        entry = _safe_wilcoxon(accs_a, accs_b)
        entry["model_a"] = m_a
        entry["model_b"] = m_b
        entry["cv_type"] = f"stratified_{effective_splits}fold"
        wilcoxon_tests[key] = entry

    return {
        "dataset_origin": dataset_origin,
        "real_field_measured": bool(dataset_origin not in {DATASET_ORIGIN_SYNTHETIC_POC, "UNKNOWN", "PENDING_REAL_FIELD_COLLECTION"}),
        "n_samples": int(n_samples),
        "n_splits": int(effective_splits),
        "class_names": present_labels,
        "feature_names": list(FEATURE_NAMES),
        "stratified_cv": stratified_results,
        "lolo_cv": lolo_cv,
        "feature_ablation": ablation_rows,
        "wilcoxon_tests": wilcoxon_tests,
    }
