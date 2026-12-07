# Contributing to ThermoSonar-RC

Contributions, bug reports, hardware telemetry compatibility patches, and cross-device validation logs are welcome!

## Development Setup

```powershell
git clone https://github.com/Gar07/ThermoSonar-RC.git
cd ThermoSonar-RC
.\install.bat
```

Or manually:

```powershell
pip install -r requirements.txt
python thermosonar_app.py --mode setup-lhm
python -m pytest tests/test_pipeline.py tests/test_real_runner.py tests/test_self_benchmark.py -v
```

## Guidelines
1. **Keep Core Modules Lightweight & Spawn-Safe:** Do not introduce heavy ML frameworks (`torch`, `tensorflow`, `aeon`, `sktime`) or GUI imports into `src/probe.py`, `src/features.py`, `src/models.py`, `src/diagnose.py`, `src/self_benchmark.py`, or `src/_burn_worker.py`.
2. **Preserve Hardware Safety Invariants:** Never bypass the hard flat-surface confirmation (`surface_confirmed=True`) or the 95 °C hardware kill-switch (`kill_switch_c = 95.0`).
3. **Maintain Data Honesty:** Keep synthetic proof-of-concept data (`outputs/poc_synthetic/`, tagged `SYNTHETIC_2RC_POC`) strictly separated from real hardware measurements (`outputs/real/`, tagged `REAL_FIELD_MEASURED`).
4. **Tests Required:** Run `pytest` and verify `python thermosonar_app.py --mode selfcheck --verify-workers` before opening a Pull Request.
