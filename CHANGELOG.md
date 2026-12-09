# Changelog

All notable changes to **ThermoSonar-RC** are documented in this file.

## [2.2.0] — 2026-12-08
### Added
- **Desktop PC, Hybrid CPU & 1 Hz LHM Auto-Normalization (`src/device_normalization.py`):**
  - Automatic form-factor detection (`auto | desktop | laptop | raw`) from CPU model strings and sustained power telemetry (`--device-profile` CLI flag + Desktop GUI & Streamlit selectors).
  - Detrended Phase 0 baseline lock separating gentle monotonic passive cooling drift ($\sigma_{\text{detrended}} < 0.50\text{ °C}$) from real thermal instability or spikes.
  - Idle single-core OS background boost suppression (`> 6 °C` above core median when `CPU Usage < 18%` outside active pulses) without altering active load measurements.
  - Adaptive LHM 1 Hz RAPL power-to-DTS lag & phase-edge boxcar straddle de-smearing, reducing real desktop Foster 2-RC Fit RMSE by > 55% and restoring accurate hysteresis phase loop `H_loop` geometry.
  - Hybrid P/E-core (`>= 10` cores) active-cluster spatial spread (`P95 - P40`) and non-thermal PL2 $\rightarrow$ PL1 BIOS power-limit clock retention guard when $T_{\text{peak}} < 82\text{ °C}$.
  - Dedicated calibrated Split Conformal **`DESKTOP_2RC_REFERENCE`** engine for desktop tower/AIO coolers (65 W–125 W+) while keeping extracted physical impedances unwarped and raw CSV logs untouched on disk.
- **Portable Release Archive `ThermoSonar-RC-v2.2.0-win64-portable.zip`:** Bundled with updated hidden imports and pre-configured LibreHardwareMonitor v0.9.6.

## [2.1.0] — 2026-12-07
### Added
- **Standalone Intrinsic Self-Benchmarking Engine (`src/self_benchmark.py`):** Evaluates any single laptop or desktop PC without requiring an external training dataset via sublinear forced-convection scaling $s_P = \operatorname{clip}((38/\Delta P_{\text{sust}})^{0.38}, 0.55, 1.55)$, modal partition $\Phi_{\text{fast}}$, 30s cooldown recovery $\eta_{\text{cool}}$, thermal headroom, and sustained clock retention.
- **Cross-Device TDP-Normalized Comparison:** Added GUI Tab 4 (*Bandingkan Antar-Device*), CLI `--mode compare --compare-csvs ...`, Streamlit multi-CSV comparison table, and standalone HTML comparison report (`render_multi_device_html_report`).
- **Bundled LibreHardwareMonitor v0.9.6 + Auto-Installer:** Packed official `LibreHardwareMonitor-v0.9.6.zip` (MPL-2.0) into `vendor/LibreHardwareMonitor/` with automatic port-8085 XML pre-configuration (`src/lhm_manager.py`), one-click Windows UAC Admin launcher inside the Desktop GUI, and beginner-friendly `install.bat` / `scripts/setup_env.ps1`.
- **Interactive Desktop Studio GUI (`thermosonar_app.py`):** Upgraded with modern dark header bar, 4-card visual KPI strip, embedded interactive Matplotlib 2-RC & Diagnostic Quadrant preview, and 5 organized workflow tabs.
- **Portable Windows Release Archive:** `scripts/build_exe.py` now bundles pre-configured LibreHardwareMonitor and generates `ThermoSonar-RC-v2.1.0-win64-portable.zip`.

### Fixed
- Eliminated PyInstaller multi-worker OpenBLAS / paging-file OOM crashes on high-core-count CPUs (20+ threads) via pure-stdlib persistent worker pool (`src/_burn_worker.py`), PEP 562 lazy `src/__init__.py`, and early top-of-file `mp.freeze_support()`.
- Eliminated pre-spawn Phase 0 baseline temperature spikes by booting the worker pool before settle & rolling thermal-stability `--wait-idle` checks.
- Fixed `power_pkg_w` sensor display across self-check, Desktop GUI, and Streamlit.
- Prevented misleading out-of-distribution SVM argmax labels during `OOD_ALERT` by prioritizing the physics-grounded Standalone Self-Benchmark and 2-Axis Quadrant.

## [2.0.0] — 2026-11-24
### Added
- 90s Dual-Pulse 2 Hz active probe with mandatory hard flat-surface guard and 95 °C hardware kill-switch (`src/probe.py`).
- Exact causal ZOH discrete IIR Foster 2-RC system identification and 7 hardware-agnostic features (`src/features.py`).
- Track A vs Track B benchmarking (`MiniRocketLite`, `DTW1NN`, `StaticPeakBaseline`), LOLO-CV, Ablation, Wilcoxon tests (`src/models.py`).
- Split Conformal Prediction ($\alpha = 0.10$), OOD guard (`z_max > 4.0`), 2-Axis Diagnostic Quadrant, Explainable Fisher Attribution, and paired Before–After Repaste validation (`src/diagnose.py`).
- Standalone HTML report generator (`src/html_report.py`), Streamlit Web Dashboard (`app.py`), and PyInstaller executable builder (`scripts/build_exe.py`).

## [1.0.0] — 2026-10-15
### Added
- Initial architecture and prototype for non-invasive laptop thermal dissipation analysis.
