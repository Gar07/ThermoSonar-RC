"""Bundled LibreHardwareMonitor extraction, port-8085 pre-configuration, and UAC launcher.

Pure standard library module (Windows spawn-safe, zero heavy dependencies).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

DEFAULT_LHM_ZIP_NAME = "LibreHardwareMonitor-v0.9.6.zip"
DEFAULT_LHM_PORT = 8085


def resolve_vendor_lhm_dir(root_dir: Path) -> Path:
    """Locate ``vendor/LibreHardwareMonitor`` relative to workspace or frozen executable."""
    root_dir = Path(root_dir)
    candidates = [root_dir / "vendor" / "LibreHardwareMonitor"]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.insert(0, exe_dir / "vendor" / "LibreHardwareMonitor")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def has_bundled_lhm(root_dir: Path) -> bool:
    """Read-only check for bundled LHM zip or extracted executable (zero file mutation)."""
    vdir = resolve_vendor_lhm_dir(root_dir)
    return (vdir / "bin" / "LibreHardwareMonitor.exe").is_file() or (vdir / DEFAULT_LHM_ZIP_NAME).is_file()


def _write_lhm_port_config(config_path: Path, port: int = DEFAULT_LHM_PORT) -> Path:
    """Create or update LibreHardwareMonitor.config so Remote Web Server runs on ``port``."""
    desired = {
        "runWebServerMenuItem": "true",
        "listenerIp": "+",
        "listenerPort": str(int(port)),
        "authenticationEnabled": "false",
    }

    if config_path.is_file():
        try:
            tree = ET.parse(config_path)
            root = tree.getroot()
        except ET.ParseError:
            root = ET.Element("configuration")
            tree = ET.ElementTree(root)
    else:
        root = ET.Element("configuration")
        tree = ET.ElementTree(root)

    app_settings = root.find("appSettings")
    if app_settings is None:
        app_settings = ET.SubElement(root, "appSettings")

    existing = {el.attrib.get("key"): el for el in app_settings.findall("add") if "key" in el.attrib}
    for k, v in desired.items():
        if k in existing:
            existing[k].set("value", v)
        else:
            ET.SubElement(app_settings, "add", {"key": k, "value": v})

    try:
        ET.indent(tree, space="  ")
    except Exception:
        pass
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(config_path, encoding="utf-8", xml_declaration=True)
    return config_path


def ensure_lhm_extracted_and_configured(
    root_dir: Path,
    port: int = DEFAULT_LHM_PORT,
) -> dict[str, Any]:
    """Ensure bundled LibreHardwareMonitor is extracted and configured for port ``port``."""
    vdir = resolve_vendor_lhm_dir(root_dir)
    zip_path = vdir / DEFAULT_LHM_ZIP_NAME
    bin_dir = vdir / "bin"
    exe_path = bin_dir / "LibreHardwareMonitor.exe"

    zip_found = zip_path.is_file()
    if not exe_path.is_file() and zip_found:
        bin_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(bin_dir)

    exe_ready = exe_path.is_file()
    cfg_path: Path | None = None
    if exe_ready:
        cfg_path = _write_lhm_port_config(bin_dir / "LibreHardwareMonitor.config", port=port)

    return {
        "vendor_dir": str(vdir),
        "bundled_zip_found": zip_found,
        "exe_ready": exe_ready,
        "exe_path": str(exe_path) if exe_ready else None,
        "config_path": str(cfg_path) if cfg_path is not None else None,
        "port": int(port),
    }


def launch_bundled_lhm_admin(
    root_dir: Path,
    lhm_url: str = "http://localhost:8085/data.json",
    wait_s: float = 6.0,
) -> dict[str, Any]:
    """Extract, pre-configure port 8085, launch LibreHardwareMonitor via UAC, and wait until online."""
    from .probe import fetch_lhm_snapshot

    snap_now = fetch_lhm_snapshot(url=lhm_url, timeout_s=0.6)
    if snap_now.get("available"):
        return {
            "launched": False,
            "online": True,
            "exe_path": None,
            "message": "LibreHardwareMonitor HTTP API sudah aktif dan siap digunakan.",
        }

    info = ensure_lhm_extracted_and_configured(root_dir, port=DEFAULT_LHM_PORT)
    if not info["exe_ready"] or not info["exe_path"]:
        return {
            "launched": False,
            "online": False,
            "exe_path": None,
            "message": (
                "Paket LibreHardwareMonitor tidak ditemukan di vendor/LibreHardwareMonitor. "
                "Jalankan install.bat atau unduh LibreHardwareMonitor secara manual."
            ),
        }

    exe_path = Path(info["exe_path"])
    if sys.platform != "win32":
        return {
            "launched": False,
            "online": False,
            "exe_path": str(exe_path),
            "message": "Auto-launch LibreHardwareMonitor hanya didukung pada sistem operasi Windows.",
        }

    rc = int(
        ctypes.windll.shell32.ShellExecuteW(  # type: ignore[attr-defined]
            None,
            "runas",
            str(exe_path),
            None,
            str(exe_path.parent),
            1,
        )
    )
    if rc <= 32:
        return {
            "launched": False,
            "online": False,
            "exe_path": str(exe_path),
            "message": "Permintaan izin Administrator (UAC) dibatalkan atau gagal menjalankan LHM.",
        }

    deadline = time.perf_counter() + max(1.0, float(wait_s))
    online = False
    while time.perf_counter() < deadline:
        time.sleep(0.6)
        snap = fetch_lhm_snapshot(url=lhm_url, timeout_s=0.8)
        if snap.get("available"):
            online = True
            break

    msg = (
        "LibreHardwareMonitor aktif sebagai Administrator & Remote Web Server port 8085 ONLINE!"
        if online
        else "LibreHardwareMonitor diluncurkan. Tunggu beberapa detik lalu klik 'Cek Sensor LHM'."
    )
    return {
        "launched": True,
        "online": online,
        "exe_path": str(exe_path),
        "message": msg,
    }
