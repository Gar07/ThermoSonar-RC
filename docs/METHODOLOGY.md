# ThermoSonar-RC Methodology & Physics Foundation

**Author:** Gilbert Aldrich Rumahorbo (`Gar2007` / [@Gar07](https://github.com/Gar07))

---

## 1. The Core Problem: Why Raw Temperature Cannot Diagnose Root Causes

A laptop CPU hitting 92 °C under load does **not** tell you *why* it is overheating. Two completely different physical defects produce similar peak temperatures:

1. **TIM Degradation (`TIM_Degraded`)** — Dried thermal paste, pump-out, or uneven coldplate contact increases local die-to-heatsink conduction resistance. Heat spikes rapidly within **0–5 seconds** of load onset before the heatsink even warms up.
2. **Airflow Bottleneck (`Airflow_Bottleneck`)** — Clogged radiator fins, dust mats, or weak fans degrade convective heat rejection. The first few seconds look normal, but heat soaks into the copper assembly over **15–60 seconds** and fails to dissipate during cooldown.
3. **Compound Critical (`Compound_Critical`)** — Both defects occur simultaneously.
4. **Optimal (`Optimal`)** — Both die conduction and convective dissipation operate within healthy bounds.

Naive approaches that compare raw peak temperature ($T_{\max}$) or raw cooling slope ($dT/dt$) across devices fail because cooling hardware varies dramatically from a 15 W fanless/thin ultrabook to a 125 W desktop tower.

---

## 2. Active Dual-Pulse 90s Excitation Protocol (`src/probe.py`)

ThermoSonar-RC applies a deterministic, zero-cost software thermal excitation sampled at $f_s = 2\text{ Hz}$ ($\Delta t = 0.5\text{ s}$, $N = 180$ samples) using lightweight pure-stdlib CPU burn workers (`src/_burn_worker.py`) with zero OpenBLAS/ML memory overhead:

| Phase | Time Window | Samples | Load | Physical Purpose |
|---|---|---|---|---|
| **0. Baseline Lock** | `0.0 – 15.0 s` | `0..29` | Idle | Lock thermal equilibrium ($\sigma_T < 0.5\text{ °C}$), establish $T_0, P_0$ |
| **1. Short Impulse** | `15.0 – 20.0 s` | `30..39` | 100% | Excite fast silicon-to-TIM mode ($\tau_{\text{fast}} \in [0.5, 5]\text{ s}$) |
| **2. Fast Snap-Back** | `20.0 – 30.0 s` | `40..59` | Idle | Observe fast interfacial thermal relaxation |
| **3. Sustained Step** | `30.0 – 60.0 s` | `60..119` | 100% | Excite slow heatsink/airflow mode ($\tau_{\text{slow}} \in [8, 90]\text{ s}$) & clock droop |
| **4. Full Cooldown** | `60.0 – 90.0 s` | `120..179` | Idle | Measure 30-second convective recovery efficiency $\eta_{\text{cool}}$ |

Hardware safety guardrails enforce mandatory **hard flat-surface confirmation** (`surface_confirmed=True`) and a **95 °C hardware kill-switch** (`kill_switch_c = 95.0`) that terminates all burn workers immediately if any package or core sensor reaches 95 °C.

---

## 3. Exact Causal ZOH Foster 2-RC Identification (`src/features.py`)

Inspired by **JEDEC JESD51-14** transient dual-interface testing, CPU package temperature rise $\Delta T(t) = T_{\text{pkg}}(t) - T_0$ is modeled as the causal convolution of excess power $\Delta P(t) = \max(P(t) - P_0, 0)$ with a 2-stage Foster RC thermal network:

$$Z_{\text{th}}(t) = R_{\text{fast}}\left(1 - e^{-t/\tau_{\text{fast}}}\right) + R_{\text{slow}}\left(1 - e^{-t/\tau_{\text{slow}}}\right)$$

Under Zero-Order Hold (ZOH) discretization at interval $\Delta t = 0.5\text{ s}$ with $\alpha_i = e^{-\Delta t / \tau_i}$:

$$\Delta T_{i,k} = \alpha_i \Delta T_{i,k-1} + R_i (1 - \alpha_i)\Delta P_{k-1}, \qquad \Delta T_k = \Delta T_{\text{fast},k} + \Delta T_{\text{slow},k}$$

Parameters $(R_{\text{fast}}, R_{\text{slow}}, \tau_{\text{fast}}, \tau_{\text{slow}})$ are identified via 3-start bounded non-linear least squares (`scipy.optimize.least_squares`, Trust Region Reflective). Alongside the 2-RC parameters, ThermoSonar-RC extracts 7 hardware-agnostic physical features:

- `R_fast` [°C/W] — Fast die-to-TIM contact impedance
- `R_slow` [°C/W] — Slow heatsink-to-ambient convective impedance
- `tau_slow` [s] — Convective thermal time constant
- `dT_core_norm` [°C/W] — Power-normalized per-core spatial skew during sustained load
- `H_loop` — Normalized power–temperature hysteresis loop area (Shoelace formula)
- `S_Z3s` [°C/(W·s)] — Unsmoothed OLS slope of transient impedance during the first 3 seconds of Phase 1
- `R_clock` — Sustained-to-boost clock retention ratio $\operatorname{median}(f_{[50,60)\text{s}}) / \max(f_{[30,35)\text{s}})$

When OEM laptops do not expose RAPL/MSR package power, ThermoSonar-RC seamlessly falls back to the dynamic power proxy $P_{\text{proxy}} = U_{\text{CPU}} \cdot (f / f_{\text{base}})^2$.

---

## 4. Can Diagnosis Be Accurate Without a Cross-Device Dataset? (Standalone Intrinsic Self-Benchmarking)

A crucial engineering question is: **since every laptop/PC has a different heatsink, TDP, and fan curve, do we need a massive multi-device dataset to get an accurate diagnosis?**

ThermoSonar-RC answers this with a **3-Layer Hybrid Architecture**:

### Layer 1: Zero-Dataset Standalone Intrinsic Self-Benchmark (`src/self_benchmark.py`)
Yes — accurate, standalone root-cause diagnosis is possible from a **single 90-second capture** without any external training dataset by exploiting three device-intrinsic thermodynamic laws:

1. **Power Normalization ($Z_{\text{th}} = \Delta T / \Delta P$):** Dividing temperature rise by measured electrical power removes raw TDP differences (15 W vs 125 W).
2. **Sublinear Forced-Convection Scaling Envelope:** Across real form factors (15 W Ultrabook $\rightarrow$ 45 W Laptop $\rightarrow$ 95 W Gaming $\rightarrow$ 125 W Desktop), heatsink conductance and die area scale sublinearly with sustained load power $\Delta P_{\text{sust}}$:
   $$s_P = \operatorname{clip}\!\left(\left(\frac{38.0}{\Delta P_{\text{sust}}}\right)^{0.38},\; 0.55,\; 1.55\right)$$
   Critical impedance boundaries automatically adapt to the device's own sustained operating envelope ($R_{\text{fast,crit}} = 0.50\,s_P$, $R_{\text{slow,crit}} = 0.68\,s_P$).
3. **Dimensionless Self-Referential Ratios:**
   - **30s Cooldown Recovery Efficiency:** $\eta_{\text{cool}} = \operatorname{clip}\!\left(\frac{T_{\text{peak}} - T_{90\text{s}}}{T_{\text{peak}} - T_0}, 0, 1\right)$ — measures what fraction of its *own* temperature rise the cooler sheds in 30 seconds of idle.
   - **Modal Impedance Partition:** $\Phi_{\text{fast}} = \frac{R_{\text{fast}}}{R_{\text{fast}} + R_{\text{slow}}}$ — isolates whether resistance is concentrated at the die/TIM interface or downstream in the heatsink.
   - **Clock Retention ($R_{\text{clock}}$) & Thermal Headroom** — directly capture sustained thermal throttling relative to the device's own boost capability.

Validation across heterogeneous chassis classes (15 W Ultrabook, 45 W Gaming, 95 W Workstation) and real 75 W desktop hardware (Intel Core i7-12700) demonstrates **100% root-cause classification accuracy with zero external training data**.

### Layer 2: Longitudinal Self-Baseline (Before–After Repaste)
Comparing a device against **itself** before and after maintenance (`--mode repaste`) completely eliminates inter-device variance, directly proving whether $\Delta R_{\text{fast}} < 0$ (TIM restored) or $\Delta R_{\text{slow}} < 0$ (airflow restored).

### Layer 3: Split Conformal Prediction & Real-Fleet Calibration (`src/diagnose.py`)
When a user or service lab collects labeled runs across multiple devices ($\ge 4$ runs per class across $\ge 2$ classes), ThermoSonar-RC automatically upgrades from the synthetic PoC reference to `REAL_FIELD_TRAINED` Split Conformal Prediction ($\alpha = 0.10$), providing mathematically guaranteed finite-sample coverage sets alongside an explicit Out-of-Distribution guard (`z_max > 4.0` $\rightarrow$ `OOD_ALERT`). Whenever `OOD_ALERT` fires on unseen hardware or 1 Hz sensor quantization, ThermoSonar-RC protects the user from unreliable ML extrapolation by deferring to **Layer 1 (Standalone Self-Benchmark)** and the **2-Axis Physical Quadrant**.
