# ThermoSonar-RC

[![Release](https://img.shields.io/github/v/release/Gar07/ThermoSonar-RC?style=flat-square&color=0ea5e9)](https://github.com/Gar07/ThermoSonar-RC/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3b82f6.svg?style=flat-square)](pyproject.toml)
[![Platform: Windows / Linux](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-6366f1.svg?style=flat-square)](#quick-start-windows--one-click-beginner-setup)

**Non-invasive CPU & laptop thermal root-cause diagnostics** that separate **Thermal Interface Material (TIM) degradation** from **heatsink/airflow bottlenecks** in **90 seconds** without disassembling your device.

Created and maintained by **Gilbert Aldrich Rumahorbo (`Gar2007` / [@Gar07](https://github.com/Gar07))**.

---

## Why ThermoSonar-RC?

When a laptop or desktop CPU overheats, raw temperature alone cannot tell you whether to **clean dust/fans** or **repaste the CPU**. ThermoSonar-RC solves this using active transient thermal impedance spectroscopy:

- **90s Active Dual-Pulse Excitation (`src/probe.py`):** Applies a short 5s thermal impulse (isolating die-to-TIM resistance $R_{\text{fast}}$) followed by a 30s sustained step and 30s cooldown (isolating convective heatsink/airflow resistance $R_{\text{slow}}$, $\tau_{\text{slow}}$, and recovery $\eta_{\text{cool}}$).
- **Exact Foster 2-RC ZOH Identification (`src/features.py`):** Identifies 7 hardware-agnostic physical features (`R_fast`, `R_slow`, `tau_slow`, `dT_core_norm`, `H_loop`, `S_Z3s`, `R_clock`) with automatic dynamic power-proxy fallback $U_{\text{CPU}} \cdot (f / f_{\text{base}})^2$ if MSR power sensors are unavailable.
- **Desktop PC, Hybrid CPU & 1 Hz Sensor Auto-Normalization (`src/device_normalization.py`):** Automatically detects Desktop vs. Laptop form factors (`--device-profile auto|desktop|laptop|raw`), compensates LibreHardwareMonitor 1 Hz RAPL boxcar power lag, suppresses isolated idle single-core OS spikes, evaluates detrended Phase 0 passive cooling stability, handles Hybrid P/E-core spatial spread and non-thermal PL2 $\rightarrow$ PL1 BIOS power limits, and pairs Desktop runs with a dedicated `DESKTOP_2RC_REFERENCE` Split Conformal model.
- **Zero-Dataset Standalone Intrinsic Self-Benchmarking (`src/self_benchmark.py`):** Accurately classifies `Optimal`, `Airflow_Bottleneck`, `TIM_Degraded`, and `Compound_Critical` on **any** single device (15 W Ultrabook to 125 W Desktop) *without needing an external training dataset* via sublinear convective scaling $s_P = (38 / \Delta P_{\text{sust}})^{0.38}$ and dimensionless recovery invariants.
- **Cross-Device TDP-Normalized Comparison:** Fairly rank and verify multiple laptops/PCs side-by-side in the Desktop GUI, CLI, or Web Dashboard.
- **Split Conformal Prediction + OOD Guard (`src/diagnose.py`):** Provides calibrated uncertainty sets ($\alpha = 0.10$), `z_max > 4.0` Out-of-Distribution detection, 2-Axis Diagnostic Quadrant, Explainable Fisher Attribution, and paired Before–After Repaste validation.
- **All-in-One Windows Experience:** Includes bundled **LibreHardwareMonitor v0.9.6** (auto-configured for port `8085`), a one-click **UAC Admin sensor launcher**, zero-OOM pure-stdlib multi-core burn workers, and a standalone portable Windows `.exe` release.

| Foster 2-RC Transient Profiles | 2-Axis Diagnostic Quadrant & Conformal Guard |
| :---: | :---: |
| ![Dual-Pulse 2-RC Profiles](outputs/poc_synthetic/fig1_dual_pulse_2rc_profiles.png) | ![Diagnostic Quadrant](outputs/poc_synthetic/fig4_diagnostic_quadrant_conformal.png) |

---

## Quick Start (Windows — One-Click Beginner Setup)

### Option A: Portable Windows `.exe` (No Python Required!)
1. Download **`ThermoSonar-RC-v2.2.0-win64-portable.zip`** from the [GitHub Releases](https://github.com/Gar07/ThermoSonar-RC/releases) page and extract it anywhere.
2. Double-click **`Start-ThermoSonar-RC.bat`** (or `ThermoSonar-RC.exe`).
3. Click **`Aktifkan LHM (Admin)`** in the top-right bar and approve the Windows UAC prompt — the bundled LibreHardwareMonitor automatically launches with Remote Web Server port `8085` enabled.
4. Place your device on a **hard, flat surface**, check the safety confirmation box, and click **`MULAI UJI 90 DETIK OTOMATIS`**.

### Option B: Install from Source (Auto-Installer)
```powershell
git clone https://github.com/Gar07/ThermoSonar-RC.git
cd ThermoSonar-RC
.\install.bat
```
`install.bat` automatically installs all packages from `requirements.txt`, extracts and pre-configures bundled `vendor/LibreHardwareMonitor` on port `8085`, and runs a multi-worker readiness self-check.

Or install manually:
```powershell
pip install -r requirements.txt
python thermosonar_app.py --mode setup-lhm
python thermosonar_app.py
```

---

## Usage Modes (Desktop GUI, Web Dashboard & CLI)

### 1. Interactive Desktop GUI (5 Tabs)
Double-click **`ThermoSonar-RC.bat`** or run:
```powershell
python thermosonar_app.py
```
- **Tab 1 — Uji Live Otomatis (90s):** Live thermal/power readout, pre-flight idle cooling wait, visual 4-KPI dashboard, and interactive embedded Foster 2-RC / Quadrant plots.
- **Tab 2 — Analisis Log CSV:** Import HWiNFO64 or LibreHardwareMonitor `.csv` logs directly.
- **Tab 3 — Validasi Repaste & Dataset:** Quantify exact $\Delta R_{\text{fast}}$, $\Delta R_{\text{slow}}$, and health score improvements Before vs. After maintenance.
- **Tab 4 — Bandingkan Antar-Device:** Compare 2+ laptops/PCs (or compare your machine against built-in 15W/45W/85W healthy reference profiles) on TDP-normalized efficiency.
- **Tab 5 — Self-Check & Pengaturan:** Hardware readiness + multi-worker stress verification and bundled LHM setup.

### 2. Interactive Web Dashboard (Streamlit)
Double-click **`ThermoSonar-Web-Dashboard.bat`** or run:
```powershell
streamlit run app.py
```

### 3. Automated CLI Reference
```powershell
# Verify system readiness, Foster 2-RC solver, bundled LHM, and multi-core worker pool
python thermosonar_app.py --mode selfcheck --verify-workers

# Extract & configure bundled LibreHardwareMonitor (Port 8085)
python thermosonar_app.py --mode setup-lhm

# Run automated 90s live probe (with up to 30s pre-flight idle stabilization & auto Desktop/Laptop normalization)
python thermosonar_app.py --mode live --surface-confirmed --wait-idle 30 --ambient 26 --device-profile auto

# Diagnose an existing HWiNFO64 / LibreHardwareMonitor CSV capture (auto|desktop|laptop|raw)
python thermosonar_app.py --mode csv --csv path\to\capture.csv --device-profile auto

# Paired Before-After Repaste comparison
python thermosonar_app.py --mode repaste --before before.csv --after after.csv

# Cross-device normalized thermal comparison (2+ different laptops/PCs)
python thermosonar_app.py --mode compare --compare-csvs laptop_a.csv laptop_b.csv pc_c.csv

# Run full synthetic PoC benchmark suite & 300-DPI plot generator
python -m src.run_experiments

# Generate standalone demo HTML diagnostic report
python -m src.html_report --demo outputs/poc_synthetic/demo_diagnostic_report.html

# Build portable Windows executable & release archive
python scripts/build_exe.py
```

---

## Hardware Safety Protocol & Data Integrity

> **MANDATORY HARDWARE SAFETY RULES:**
> - **Hard Flat Surface Only:** Always run active 90s Dual-Pulse tests on a hard, flat desk. **NEVER** run on cloth, beds, pillows, sofas, or thick mousepads that block bottom air vents.
> - **95 °C Hardware Kill-Switch:** `kill_switch_c = 95.0` continuously monitors CPU package and all individual cores, terminating all burn worker processes immediately if temperature reaches **95 °C**.

### Separation of `SYNTHETIC_2RC_POC` vs. Real-Device Data
- Pre-generated benchmark tables and figures inside `outputs/poc_synthetic/` are strictly tagged **`SYNTHETIC_2RC_POC`** (`real_field_measured: false`).
- All live and CSV field captures are saved separately under `data/real/` and `outputs/real/` tagged **`REAL_FIELD_MEASURED`**.
- Once you record $\ge 4$ labeled runs per class across $\ge 2$ classes, ThermoSonar-RC automatically upgrades its conformal classifier from the synthetic reference to `REAL_FIELD_TRAINED`, while **Standalone Intrinsic Self-Benchmarking** works accurately from your very first run.

---

## Architecture & Methodology Deep Dive

See **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** for full equations, Foster 2-RC ZOH derivation, why **Standalone Intrinsic Self-Benchmarking** accurately diagnoses heterogeneous cooling systems without external datasets, and when fleet calibration helps.

### Repository Layout
```text
ThermoSonar-RC/
├── thermosonar_app.py             # Desktop GUI studio + automated CLI entrypoint
├── app.py                         # Interactive Streamlit web dashboard
├── install.bat                    # One-click Windows beginner installer
├── ThermoSonar-RC.bat             # Double-click Desktop GUI launcher
├── ThermoSonar-Web-Dashboard.bat  # Double-click Streamlit web launcher
├── pyproject.toml                 # PEP 621 package metadata & dependencies
├── requirements.txt               # Runtime & test Python dependencies
├── docs/
│   └── METHODOLOGY.md             # Physics, 2-RC equations & self-benchmark theory
├── src/
│   ├── _burn_worker.py            # Pure-stdlib zero-OpenBLAS CPU burn worker
│   ├── probe.py                   # Dual-Pulse 90s protocol, safety & LHM/CSV ingestion
│   ├── features.py                # Causal ZOH Foster 2-RC fitting & 7 physical features
│   ├── device_normalization.py    # Desktop/Hybrid CPU & 1 Hz LHM RAPL auto-normalization
│   ├── self_benchmark.py          # Zero-dataset intrinsic self-benchmark & cross-device comparison
│   ├── models.py                  # Track A vs Track B benchmarks, LOLO-CV, ablation, Wilcoxon
│   ├── diagnose.py                # Split Conformal Prediction, OOD guard, quadrant, repaste
│   ├── html_report.py             # Standalone HTML single-run & cross-device reports
│   ├── real_runner.py             # Unified real-world orchestration & quality gate
│   ├── lhm_manager.py             # Bundled LibreHardwareMonitor extraction & UAC launcher
│   └── run_experiments.py         # Reproducible benchmark & 300-DPI figure runner
├── scripts/
│   ├── setup_env.ps1              # Automated PowerShell setup & verification script
│   └── build_exe.py               # Portable Windows .exe & release zip packager
├── vendor/LibreHardwareMonitor/   # Official LibreHardwareMonitor v0.9.6 (MPL-2.0) + port 8085 config
├── data/real/metadata_template.csv
├── outputs/poc_synthetic/         # Verified SYNTHETIC_2RC_POC figures & CSV benchmarks
└── tests/                         # Automated pytest suite
```

---

## Running Tests

```powershell
python -m pytest tests/test_pipeline.py tests/test_real_runner.py tests/test_self_benchmark.py -v
```

---

## License & Author

- **Author:** **Gilbert Aldrich Rumahorbo (`Gar2007`)** — GitHub [@Gar07](https://github.com/Gar07)
- **License:** [MIT License](LICENSE)
- **Third-Party Notice:** Bundles unmodified [LibreHardwareMonitor v0.9.6](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor) under the [MPL-2.0 License](vendor/LibreHardwareMonitor/THIRD_PARTY_NOTICE.md).
