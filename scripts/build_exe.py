"""Build portable Windows executable and release ZIP archive via PyInstaller.

Produces:
  - ``dist/ThermoSonar-RC/ThermoSonar-RC.exe`` (with bundled pre-configured LibreHardwareMonitor)
  - ``dist/ThermoSonar-RC-v2.2.0-win64-portable.zip`` (ready for GitHub Releases)
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import __version__
from src.lhm_manager import ensure_lhm_extracted_and_configured

DIST_APP_DIR = PROJECT_ROOT / "dist" / "ThermoSonar-RC"
BUILD_WORK_DIR = PROJECT_ROOT / "build" / "pyinstaller"

HIDDEN_IMPORTS: tuple[str, ...] = (
    "src._burn_worker",
    "src.probe",
    "src.features",
    "src.device_normalization",
    "src.self_benchmark",
    "src.lhm_manager",
    "src.models",
    "src.diagnose",
    "src.real_runner",
    "src.html_report",
    "src.run_experiments",
    "scipy.special._cdflib",
    "scipy.optimize._minpack2",
    "scipy.signal._upfirdn_apply",
    "sklearn.utils._typedefs",
    "sklearn.utils._weight_vector",
    "sklearn.neighbors._partition_nodes",
    "sklearn.metrics._pairwise_distances_reduction._datasets_pair",
    "sklearn.metrics._pairwise_distances_reduction._middle_term_computer",
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_tkagg",
)

EXCLUDES: tuple[str, ...] = (
    "torch",
    "tensorflow",
    "keras",
    "IPython",
    "jupyter",
    "pytest",
    "streamlit",
    "docx",
    "pptx",
    "graphify",
)


def _safe_clean_dir(path: Path) -> Path | None:
    """Remove a build/dist directory robustly against transient Windows Defender/Explorer locks."""
    if not path.exists():
        return None

    def _on_exc(func: object, p: str, _exc: BaseException) -> None:
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)  # type: ignore[operator]
        except Exception:
            pass

    for _ in range(8):
        if not path.exists():
            return None
        try:
            shutil.rmtree(path, onexc=_on_exc)
        except OSError:
            pass
        if not path.exists():
            return None
        time.sleep(0.25)

    stale_parent = PROJECT_ROOT / "build"
    stale_parent.mkdir(parents=True, exist_ok=True)
    stale_target = stale_parent / f"_stale_{path.name}_{int(time.time() * 1000)}"
    path.rename(stale_target)
    return stale_target


def main() -> int:
    entry = PROJECT_ROOT / "thermosonar_app.py"
    if not entry.is_file():
        raise FileNotFoundError(f"Missing entrypoint: {entry}")

    stale_dirs: list[Path] = []
    for target_dir in (BUILD_WORK_DIR, DIST_APP_DIR):
        moved = _safe_clean_dir(target_dir)
        if moved is not None:
            stale_dirs.append(moved)

    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--name",
        "ThermoSonar-RC",
        "--distpath",
        str(PROJECT_ROOT / "dist"),
        "--workpath",
        str(BUILD_WORK_DIR),
        "--specpath",
        str(BUILD_WORK_DIR),
        "--paths",
        str(PROJECT_ROOT),
    ]
    for mod in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", mod])
    for mod in EXCLUDES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(entry))

    print("[build_exe] Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    finally:
        for stale in stale_dirs:
            try:
                shutil.rmtree(stale, ignore_errors=True)
            except Exception:
                pass

    # 1. Copy metadata template so dist/ThermoSonar-RC/ is 100% portable to any PC
    tmpl_src = PROJECT_ROOT / "data" / "real" / "metadata_template.csv"
    if tmpl_src.is_file():
        tmpl_dst = DIST_APP_DIR / "data" / "real" / "metadata_template.csv"
        tmpl_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmpl_src, tmpl_dst)

    # 2. Bundle LibreHardwareMonitor archive + pre-extracted & port-8085 pre-configured binary
    vendor_src = PROJECT_ROOT / "vendor" / "LibreHardwareMonitor"
    vendor_dst = DIST_APP_DIR / "vendor" / "LibreHardwareMonitor"
    if vendor_src.is_dir():
        vendor_dst.mkdir(parents=True, exist_ok=True)
        for fname in (
            "LibreHardwareMonitor-v0.9.6.zip",
            "LibreHardwareMonitor.default.config",
            "THIRD_PARTY_NOTICE.md",
        ):
            src_f = vendor_src / fname
            if src_f.is_file():
                shutil.copy2(src_f, vendor_dst / fname)
        lhm_info = ensure_lhm_extracted_and_configured(DIST_APP_DIR)
        print(f"[build_exe] Bundled LibreHardwareMonitor ready: {lhm_info}")

    # 3. Copy README, LICENSE, and portable double-click launcher
    for doc_name in ("README.md", "LICENSE"):
        doc_src = PROJECT_ROOT / doc_name
        if doc_src.is_file():
            shutil.copy2(doc_src, DIST_APP_DIR / doc_name)

    launcher = DIST_APP_DIR / "Start-ThermoSonar-RC.bat"
    launcher.write_text(
        "@echo off\r\n"
        "cd /d \"%~dp0\"\r\n"
        "start \"\" \"ThermoSonar-RC.exe\" %*\r\n",
        encoding="utf-8",
    )

    exe_path = DIST_APP_DIR / "ThermoSonar-RC.exe"
    if not exe_path.is_file():
        raise RuntimeError(f"Expected executable not found after PyInstaller: {exe_path}")

    # 4. Package portable release ZIP archive for GitHub Releases
    zip_base = PROJECT_ROOT / "dist" / f"ThermoSonar-RC-v{__version__}-win64-portable"
    zip_path = Path(shutil.make_archive(str(zip_base), "zip", root_dir=PROJECT_ROOT / "dist", base_dir="ThermoSonar-RC"))
    size_mb = zip_path.stat().st_size / (1024 * 1024)

    print(f"[build_exe] Success! Portable app ready at: {exe_path}")
    print(f"[build_exe] Release ZIP ready ({size_mb:.1f} MB): {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
