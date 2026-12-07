"""Dual-Pulse 90s telemetry acquisition, safety guardrails, and CSV/LHM ingestion.

Implements Milestone M1 requirements F1, F2, and F3 (R1):
- Canonical 2 Hz / 0.5 s / 180-sample Dual-Pulse 90s protocol
- Pre-flight hard flat-surface confirmation & forbidden-surface rejection
- Windows ``spawn``-safe CPU burn workers with hard 95 deg C kill-switch
- LibreHardwareMonitor HTTP API (``/data.json``) parser + ``psutil`` fallback
- HWiNFO64 / LibreHardwareMonitor / generic CSV parser with proxy power fallback
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
import io
import multiprocessing as mp
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional
import warnings

import numpy as np
import pandas as pd
import psutil
import requests

from ._burn_worker import _burn_worker_loop, _cpu_burn_worker

SAMPLING_HZ: float = 2.0
DT_S: float = 0.5
N_SAMPLES: int = 180
DURATION_S: float = 90.0

DEFAULT_LHM_URL: str = "http://localhost:8085/data.json"
DEFAULT_KILL_SWITCH_C: float = 95.0

# (phase_name, start_idx_inclusive, end_idx_exclusive, load_active)
PHASES: tuple[tuple[str, int, int, bool], ...] = (
    ("baseline_lock", 0, 30, False),    # [0.0, 15.0) s
    ("short_impulse", 30, 40, True),    # [15.0, 20.0) s
    ("snap_back", 40, 60, False),       # [20.0, 30.0) s
    ("sustained_step", 60, 120, True),  # [30.0, 60.0) s
    ("cooldown", 120, 180, False),      # [60.0, 90.0) s
)

FORBIDDEN_SURFACE_TERMS: tuple[str, ...] = (
    "bed",
    "kasur",
    "cloth",
    "kain",
    "cushion",
    "bantal",
    "mousepad",
    "mouse pad",
    "sofa",
    "blanket",
    "selimut",
    "carpet",
    "karpet",
    "pillow",
    "fabric",
    "soft",
)

_FORBIDDEN_SURFACE_RE = re.compile(
    r"(?:"
    r"\bbed\w*"
    r"|\bkasur\w*"
    r"|\bkain\w*"
    r"|\b(?:table)?cloth\w*"
    r"|\bcushion\w*"
    r"|\bbantal\w*"
    r"|\bmouse\s*pads?\b"
    r"|\bsofa\w*"
    r"|\bblanket\w*"
    r"|\bselimut\w*"
    r"|\bcarpet\w*"
    r"|\bkarpet\w*"
    r"|\bpillow\w*"
    r"|\bfabrics?\b"
    r"|\bsoft(?:ness|ish)?\b"
    r")",
    flags=re.IGNORECASE,
)

_LHM_PATH_RE = re.compile(r"^/[a-zA-Z0-9_-]+/\d+/[a-z]+/\d+")
_CORE_INDEX_RE = re.compile(r"(?:p-?core|e-?core|core|ccd)\s*#?\s*(\d+)", flags=re.IGNORECASE)
_VALUE_TOKEN_RE = re.compile(r"^\s*([-+]?\d[\d.,]*)\s*([^\d\s].*)?\s*$")

_CATEGORY_FOLDER_NAMES: frozenset[str] = frozenset(
    {
        "sensor",
        "temperatures",
        "temperature",
        "clocks",
        "clock",
        "power",
        "powers",
        "load",
        "loads",
        "voltages",
        "fans",
        "levels",
        "data",
        "factors",
        "controls",
        "throughputs",
        "timings",
    }
)

_NON_CPU_SENSOR_PREFIXES: tuple[str, ...] = (
    "/gpu-",
    "/nvme",
    "/hdd",
    "/ssd",
    "/lpc",
    "/ram",
    "/nic",
    "/battery",
    "/mainboard",
    "/motherboard",
)

_NON_CPU_HARDWARE_KEYWORDS: tuple[str, ...] = (
    "nvidia",
    "geforce",
    "radeon",
    "amdgpu",
    "iris",
    "uhd",
    "hd graphics",
    "graphics",
    "vga",
    "display",
    "igpu",
    "dgpu",
    "gpu",
    "ati.png",
    "nvidia.png",
    "motherboard",
    "mainboard",
    "nvme",
    "ssd",
    "hdd",
    "drive",
    "disk",
    "memory",
    "ram",
    "dimm",
    "battery",
    "network",
    "ethernet",
    "wi-fi",
    "wifi",
    "nic",
)

_CPU_HARDWARE_KEYWORDS: tuple[str, ...] = (
    "intel",
    "amd",
    "ryzen",
    "core",
    "xeon",
    "epyc",
    "athlon",
    "pentium",
    "celeron",
    "processor",
    "cpu",
)

_CSV_EXCLUSION_KEYWORDS: tuple[str, ...] = (
    "gpu",
    "nvidia",
    "geforce",
    "radeon",
    "amdgpu",
    "iris",
    "uhd",
    "hd graphics",
    "graphics",
    "igpu",
    "dgpu",
    "nvme",
    "hdd",
    "ssd",
    "drive",
    "disk",
    "motherboard",
    "mainboard",
    "pch",
    "vrm",
    "mos",
    "ram",
    "memory",
    "dimm",
    "dram",
    "battery",
    "network",
    "nic",
    "fan",
    "ambient",
    "system",
    "tjmax",
    "distance",
    "throttle",
    "throttling",
    "limit",
    "exceeded",
    "[yes/no]",
    "yes/no",
    "bus speed",
    "bclk",
    "ring",
    "uncore",
    "fclk",
    "uclk",
    "mclk",
    "vid",
    "c-state",
    "residency",
    "ratio",
    "voltage",
    "current",
)


@dataclass
class TelemetryRun:
    """Canonical 2 Hz (N=180, 0.0..89.5 s) Dual-Pulse thermal telemetry container."""

    time_s: np.ndarray
    temp_pkg_c: np.ndarray
    temp_cores_c: Optional[np.ndarray]
    clock_mhz: np.ndarray
    power_w: np.ndarray
    cpu_load_pct: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


def get_phase_info(k: int) -> tuple[str, bool]:
    """Return ``(phase_name, load_active)`` for canonical sample index ``k`` in ``0..179``."""
    if k < 0 or k >= N_SAMPLES:
        raise IndexError(f"Sample index {k} out of range [0, {N_SAMPLES}).")
    for name, start, end, is_load in PHASES:
        if start <= k < end:
            return name, is_load
    raise IndexError(f"Sample index {k} did not match any Dual-Pulse phase.")


def check_baseline_lock(temp_idle: np.ndarray, threshold_c: float = 0.5) -> tuple[bool, float]:
    """Check whether idle baseline temperature standard deviation is strictly below ``threshold_c``."""
    vals = np.asarray(temp_idle, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("temp_idle contains no finite temperature readings.")
    sigma_c = float(np.std(vals, ddof=0))
    return bool(sigma_c < threshold_c), sigma_c


def compute_power_proxy(
    cpu_load_pct: np.ndarray,
    clock_mhz: np.ndarray,
    clock_base_mhz: float | None = None,
) -> np.ndarray:
    """Compute hardware-agnostic power proxy ``U_CPU * (f / f_base)**2``.

    ``cpu_load_pct`` is intentionally kept in ``[0, 100]`` (not divided by 100)
    so proxy-based thermal resistance remains O(0.1..2.0) deg C / proxy-W and
    compatible with the Foster 2-RC optimizer bounds ``[0.005, 5.0]``.
    """
    u = np.asarray(cpu_load_pct, dtype=np.float64)
    f = np.asarray(clock_mhz, dtype=np.float64)
    if u.shape != f.shape:
        raise ValueError(f"Shape mismatch: cpu_load_pct {u.shape} != clock_mhz {f.shape}")

    u = np.clip(np.nan_to_num(u, nan=0.0, posinf=100.0, neginf=0.0), 0.0, 100.0)
    f = np.where(np.isfinite(f) & (f > 0.0), f, 0.0)

    if isinstance(clock_base_mhz, (bool, np.bool_)):
        raise TypeError("clock_base_mhz must be a numeric frequency in MHz (or None), not bool.")

    if clock_base_mhz is not None and np.isfinite(clock_base_mhz) and float(clock_base_mhz) > 0.0:
        f_base = float(clock_base_mhz)
    else:
        if clock_base_mhz is not None:
            warnings.warn(
                f"Invalid clock_base_mhz={clock_base_mhz!r}; inferring base clock from positive finite clock_mhz median.",
                RuntimeWarning,
                stacklevel=2,
            )
        pos = f[f > 0.0]
        if pos.size > 0:
            f_base = float(np.median(pos))
        else:
            warnings.warn(
                "No positive finite clock_mhz samples available; returning zero power proxy.",
                RuntimeWarning,
                stacklevel=2,
            )
            return np.zeros_like(u, dtype=np.float64)

    p = u * (f / f_base) ** 2
    return np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)


def _validate_surface_safety(surface_confirmed: bool, surface_description: str | None) -> None:
    """Enforce hard flat-surface confirmation before any I/O or worker spawn."""
    if surface_confirmed is not True:
        raise ValueError(
            "Hard flat-surface confirmation required (surface_confirmed=True). "
            "Running on bed/kasur, cloth/kain, cushion/bantal, mousepad, sofa, or blanket is prohibited."
        )
    if surface_description:
        normalized_desc = re.sub(r"[_-]+", " ", surface_description)
        match = _FORBIDDEN_SURFACE_RE.search(normalized_desc)
        if match:
            raise ValueError(
                f"Forbidden soft/insulating surface detected ({match.group(0)!r}). "
                "Place the laptop on a hard, flat, unobstructed surface before probing."
            )


def _resolve_default_workers(n_workers: int | None = None) -> int:
    """Resolve safe CPU burn worker count scaled by cores and available RAM."""
    if n_workers is not None:
        return max(0, int(n_workers))
    base = max(1, (mp.cpu_count() or 2) - 1)
    cap_ram = base
    try:
        avail_mb = int(psutil.virtual_memory().available // (1024 * 1024))
        cap_ram = max(1, avail_mb // 48)
    except Exception:
        pass
    return max(1, min(base, cap_ram, 24))


def _start_burn_workers(n_workers: int, ctx: mp.context.BaseContext) -> tuple[list[Any], Any]:
    stop_event = ctx.Event()
    workers: list[Any] = []
    for idx in range(n_workers):
        proc = ctx.Process(
            target=_cpu_burn_worker,
            args=(stop_event,),
            name=f"ThermoSonarBurn_{idx}",
            daemon=True,
        )
        proc.start()
        workers.append(proc)
    return workers, stop_event


def _start_burn_pool(n_workers: int, ctx: mp.context.BaseContext) -> tuple[list[Any], Any, Any]:
    """Start a persistent zero-ML burn pool paused cleanly via ``work_event``."""
    work_event = ctx.Event()
    stop_event = ctx.Event()
    workers: list[Any] = []
    for idx in range(n_workers):
        proc = ctx.Process(
            target=_burn_worker_loop,
            args=(work_event, stop_event),
            name=f"ThermoSonarBurn_{idx}",
            daemon=True,
        )
        proc.start()
        workers.append(proc)
    return workers, work_event, stop_event


def _stop_burn_workers(
    workers: list[Any],
    stop_event: Any | None,
    join_timeout_s: float = 1.0,
    immediate_terminate: bool = False,
    work_event: Any | None = None,
) -> None:
    if work_event is not None:
        try:
            work_event.clear()
        except Exception:
            pass
    if stop_event is not None:
        try:
            stop_event.set()
        except Exception:
            pass
    if not workers:
        return

    if not immediate_terminate:
        deadline = time.perf_counter() + 0.08
        while time.perf_counter() < deadline and any(p.is_alive() for p in workers):
            time.sleep(0.01)

    for p in workers:
        if p.is_alive():
            try:
                p.terminate()
            except Exception:
                pass

    for p in workers:
        try:
            p.join(timeout=join_timeout_s)
        except Exception:
            pass

    for p in workers:
        if p.is_alive():
            try:
                p.kill()
                p.join(timeout=0.5)
            except Exception:
                pass


def _parse_lhm_value(raw: Any) -> tuple[float | None, str]:
    """Parse LHM formatted sensor value (e.g. ``'65,2 °C'``, ``'3,491.5 MHz'``, ``'3.5 GHz'``)."""
    if raw is None:
        return None, ""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return (val, "") if np.isfinite(val) else (None, "")

    text = str(raw).strip()
    if not text or text.lower() in {"-", "--", "n/a", "na", "nan", "null"}:
        return None, ""

    m = _VALUE_TOKEN_RE.match(text)
    if not m:
        return None, ""

    num_str = m.group(1)
    unit = (m.group(2) or "").strip()
    unit_lower = unit.lower()

    if "," in num_str and "." in num_str:
        if num_str.rfind(".") > num_str.rfind(","):
            num_str = num_str.replace(",", "")
        else:
            num_str = num_str.replace(".", "").replace(",", ".")
    elif "," in num_str:
        if ("mhz" in unit_lower or "rpm" in unit_lower) and re.fullmatch(r"\d{1,3}(,\d{3})+", num_str):
            num_str = num_str.replace(",", "")
        else:
            num_str = num_str.replace(",", ".")

    try:
        val = float(num_str)
    except ValueError:
        return None, unit
    if not np.isfinite(val):
        return None, unit

    if "ghz" in unit_lower:
        val *= 1000.0
        unit = "MHz"
    elif "°f" in unit_lower or unit_lower == "f":
        val = (val - 32.0) * (5.0 / 9.0)
        unit = "°C"

    return val, unit


def _normalize_lhm_category(raw_cat: str | None, unit: str, sensor_id: str, image_url: str) -> str:
    combined = f"{raw_cat or ''} {sensor_id} {image_url}".lower()
    if "temperature" in combined or "°c" in unit.lower() or unit.strip().lower() in {"c", "°c"}:
        return "Temperature"
    if "power" in combined or unit.strip().lower() == "w":
        return "Power"
    if "clock" in combined or "mhz" in unit.lower() or "ghz" in unit.lower():
        return "Clock"
    if "load" in combined or "%" in unit:
        return "Load"
    return ""


def _direct_cpu_sensor_leaves(node: dict[str, Any]) -> bool:
    """Return True if node directly contains CPU category folders or CPU leaf sensors."""
    for child in node.get("Children") or []:
        if not isinstance(child, dict):
            continue
        csid = str(child.get("SensorId", "")).lower()
        if csid.startswith(("/intelcpu/", "/amdcpu/", "/cpu/")):
            return True
        ctext = str(child.get("Text", "")).strip().lower()
        if ctext in _CATEGORY_FOLDER_NAMES:
            for leaf in child.get("Children") or []:
                if isinstance(leaf, dict):
                    lsid = str(leaf.get("SensorId", "")).lower()
                    if lsid.startswith(("/intelcpu/", "/amdcpu/", "/cpu/")):
                        return True
    return False


def _is_non_cpu_hardware_node(text: str, image_url: str, sensor_id: str) -> bool:
    img_low = image_url.lower()
    sid_low = sensor_id.strip().lower()
    txt_low = text.strip().lower()
    low = f"{txt_low} {img_low} {sid_low}"

    # Explicit CPU indicators exempt authentic CPU nodes
    if "cpu.png" in img_low or sid_low.startswith(("/intelcpu/", "/amdcpu/", "/cpu/")):
        return False

    # Host container and non-CPU icons / SensorId prefixes / hardware keywords
    if "computer.png" in img_low:
        return True
    if sid_low.startswith(_NON_CPU_SENSOR_PREFIXES):
        return True
    if any(k in low for k in _NON_CPU_HARDWARE_KEYWORDS) or re.search(r"\barc\b", txt_low):
        return True
    return False


def _is_host_container(node: dict[str, Any]) -> bool:
    """Return True if node is a computer/host container wrapping multiple hardware devices."""
    image_url = str(node.get("ImageURL", "") or "").lower()
    sensor_id = str(node.get("SensorId", "") or "").strip().lower()
    if "computer.png" in image_url:
        return True
    if "cpu.png" in image_url or sensor_id.startswith(("/intelcpu/", "/amdcpu/", "/cpu/")):
        return False
    children = node.get("Children") or []
    for child in children:
        if not isinstance(child, dict):
            continue
        c_img = str(child.get("ImageURL", "") or "").lower()
        c_txt = str(child.get("Text", "") or "").strip()
        c_txt_low = c_txt.lower()
        c_sid = str(child.get("SensorId", "") or "")
        if "cpu.png" in c_img or "computer.png" in c_img:
            return True
        if _is_non_cpu_hardware_node(c_txt, c_img, c_sid):
            return True
        # A child with grandchildren whose text is not a category folder indicates a device node
        grandkids = child.get("Children") or []
        if grandkids and c_txt_low not in _CATEGORY_FOLDER_NAMES:
            if any(isinstance(gk, dict) and (gk.get("Children") or str(gk.get("Text", "")).strip().lower() in _CATEGORY_FOLDER_NAMES) for gk in grandkids):
                return True
    return False


def _is_cpu_hardware_node(node: dict[str, Any]) -> bool:
    text = str(node.get("Text", "") or "").strip()
    text_low = text.lower()
    if text_low in _CATEGORY_FOLDER_NAMES:
        return False
    image_url = str(node.get("ImageURL", "") or "")
    sensor_id = str(node.get("SensorId", "") or "")
    if "computer.png" in image_url.lower() or _is_host_container(node):
        return False
    if _is_non_cpu_hardware_node(text, image_url, sensor_id):
        return False
    if "cpu.png" in image_url.lower() or sensor_id.strip().lower().startswith(("/intelcpu/", "/amdcpu/", "/cpu/")):
        return True
    if any(k in text_low for k in _CPU_HARDWARE_KEYWORDS):
        return True
    return _direct_cpu_sensor_leaves(node)


def parse_lhm_tree(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse LibreHardwareMonitor ``/data.json`` recursive tree into normalized CPU sensors."""
    empty_result: dict[str, Any] = {
        "available": False,
        "cpu_model": None,
        "temp_pkg_c": None,
        "temp_cores_c": [],
        "power_pkg_w": None,
        "clock_mhz": None,
        "cpu_load_pct": None,
        "error": None,
    }
    if not isinstance(payload, dict) or not payload:
        empty_result["error"] = "Empty or non-dict LHM payload."
        return empty_result

    cpu_model: str | None = None
    temp_entries: list[tuple[str, float]] = []
    power_entries: list[tuple[str, float]] = []
    clock_entries: list[tuple[str, float]] = []
    load_entries: list[tuple[str, float]] = []

    def _walk(node: dict[str, Any], hw_is_cpu: bool | None, cat_hint: str) -> None:
        nonlocal cpu_model
        text = str(node.get("Text", "") or "")
        text_low = text.strip().lower()
        image_url = str(node.get("ImageURL", "") or "")
        sensor_id = str(node.get("SensorId", "") or "")
        explicit_type = str(node.get("Type") or node.get("SensorType") or "")
        children = node.get("Children") or []

        next_hw = hw_is_cpu
        if children:
            if "computer.png" in image_url.lower() or _is_host_container(node):
                # Host containers hold multiple devices; never inherit CPU flag or set cpu_model
                next_hw = None
            elif text_low in _CATEGORY_FOLDER_NAMES:
                # Only category folders (Temperatures, Power, Clocks, Load, ...) inherit hw_is_cpu
                next_hw = hw_is_cpu
            elif _is_non_cpu_hardware_node(text, image_url, sensor_id):
                return
            elif _is_cpu_hardware_node(node):
                next_hw = True
                if cpu_model is None and text.strip():
                    cpu_model = text.strip()
            else:
                next_hw = None

        next_cat = cat_hint
        if text_low in {"temperatures", "temperature"}:
            next_cat = "Temperature"
        elif text_low in {"power", "powers"}:
            next_cat = "Power"
        elif text_low in {"clocks", "clock"}:
            next_cat = "Clock"
        elif text_low in {"load", "loads"}:
            next_cat = "Load"
        elif explicit_type:
            next_cat = _normalize_lhm_category(explicit_type, "", sensor_id, image_url) or next_cat

        if not children:
            sid_low = sensor_id.strip().lower()
            if sid_low.startswith(_NON_CPU_SENSOR_PREFIXES):
                return
            val, unit = _parse_lhm_value(node.get("Value"))
            if val is None:
                return
            cat = _normalize_lhm_category(explicit_type or next_cat, unit, sensor_id, image_url)
            is_cpu_leaf = next_hw is True or (
                next_hw is None
                and (
                    sid_low.startswith(("/intelcpu/", "/amdcpu/", "/cpu/"))
                    or "cpu" in text_low
                    or text_low.startswith(("core #", "p-core", "e-core", "core (tctl"))
                )
            )
            if not is_cpu_leaf:
                return

            if cat == "Temperature":
                temp_entries.append((text_low, val))
            elif cat == "Power":
                power_entries.append((text_low, val))
            elif cat == "Clock":
                clock_entries.append((text_low, val))
            elif cat == "Load":
                load_entries.append((text_low, val))
            return

        for child in children:
            if isinstance(child, dict):
                _walk(child, next_hw, next_cat)

    _walk(payload, None, "")

    # Select core temperatures (exclude tjmax / distance / average / max)
    indexed_cores: list[tuple[int, str, float]] = []
    for name, val in temp_entries:
        if any(bad in name for bad in ("tjmax", "distance", "average", "avg", "max", "package", "tctl", "tdie")):
            continue
        m = _CORE_INDEX_RE.search(name)
        if m:
            indexed_cores.append((int(m.group(1)), name, val))
    indexed_cores.sort(key=lambda item: (item[0], item[1]))
    temp_cores_c = [item[2] for item in indexed_cores]

    # Select CPU package temperature (strictly exclude Distance to TjMax / TjMax)
    temp_pkg_c: float | None = None
    valid_temps = [(n, v) for n, v in temp_entries if "tjmax" not in n and "distance" not in n]
    for priority_tokens in (
        ("cpu package",),
        ("core (tctl/tdie)", "cpu tctl/tdie", "cpu tdie", "tctl/tdie"),
        ("core max", "cpu max"),
    ):
        for name, val in valid_temps:
            if any(tok in name for tok in priority_tokens):
                temp_pkg_c = float(val)
                break
        if temp_pkg_c is not None:
            break
    if temp_pkg_c is None and temp_cores_c:
        temp_pkg_c = float(np.mean(temp_cores_c))

    # Select CPU package power
    power_pkg_w: float | None = None
    for priority_tokens in (
        ("cpu package",),
        ("package",),
        ("cpu ppt", "ppt"),
        ("cpu cores", "ia cores"),
    ):
        for name, val in power_entries:
            if any(tok in name for tok in priority_tokens):
                power_pkg_w = float(val)
                break
        if power_pkg_w is not None:
            break

    # Select CPU core clock (median of core clocks, excluding Bus Speed / BCLK / Ring / Uncore)
    core_clocks = [
        val
        for name, val in clock_entries
        if not any(bad in name for bad in ("bus speed", "bclk", "ring", "uncore", "fclk", "uclk", "mclk"))
        and _CORE_INDEX_RE.search(name)
    ]
    if core_clocks:
        clock_mhz: float | None = float(np.median(core_clocks))
    else:
        non_bus_clocks = [
            val
            for name, val in clock_entries
            if not any(bad in name for bad in ("bus speed", "bclk", "ring", "uncore"))
        ]
        clock_mhz = float(np.median(non_bus_clocks)) if non_bus_clocks else None

    # Select CPU total load
    cpu_load_pct: float | None = None
    for name, val in load_entries:
        if "cpu total" in name or "total cpu" in name:
            cpu_load_pct = float(val)
            break
    if cpu_load_pct is None and load_entries:
        core_loads = [val for name, val in load_entries if _CORE_INDEX_RE.search(name)]
        if core_loads:
            cpu_load_pct = float(np.mean(core_loads))

    has_any = any(
        x is not None for x in (temp_pkg_c, power_pkg_w, clock_mhz, cpu_load_pct)
    ) or bool(temp_cores_c)

    if not has_any:
        empty_result["error"] = "No CPU sensors discovered in LHM payload."
        return empty_result

    return {
        "available": True,
        "cpu_model": cpu_model,
        "temp_pkg_c": temp_pkg_c,
        "temp_cores_c": temp_cores_c,
        "power_pkg_w": power_pkg_w,
        "clock_mhz": clock_mhz,
        "cpu_load_pct": cpu_load_pct,
        "error": None,
    }


def fetch_lhm_snapshot(
    url: str = DEFAULT_LHM_URL,
    timeout_s: float = 1.0,
) -> dict[str, Any]:
    """Fetch and parse a live LibreHardwareMonitor ``/data.json`` snapshot."""
    try:
        resp = requests.get(url, timeout=timeout_s)
        resp.raise_for_status()
        payload = resp.json()
        return parse_lhm_tree(payload)
    except (requests.RequestException, ValueError, TypeError) as exc:
        return {
            "available": False,
            "cpu_model": None,
            "temp_pkg_c": None,
            "temp_cores_c": [],
            "power_pkg_w": None,
            "clock_mhz": None,
            "cpu_load_pct": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _default_mock_sensor_factory(
    ambient_temp_c: float,
    clock_base_mhz: float,
    mock_kill_switch_spike: bool,
    kill_switch_c: float,
) -> Callable[[int, float, bool], dict[str, Any]]:
    """Create a deterministic synthetic Dual-Pulse 2-RC sensor callback for ``mock_mode``."""
    t0 = ambient_temp_c + 14.0
    p_idle = 6.0
    p_load = 44.0
    r_fast, r_slow = 0.22, 0.50
    alpha_f = float(np.exp(-DT_S / 1.5))
    alpha_s = float(np.exp(-DT_S / 22.0))
    rng = np.random.default_rng(2026)

    state = {"tf": 0.0, "ts": 0.0, "dp_prev": 0.0}

    def _sense(k: int, t_s: float, is_load: bool) -> dict[str, Any]:
        del t_s
        state["tf"] = alpha_f * state["tf"] + r_fast * (1.0 - alpha_f) * state["dp_prev"]
        state["ts"] = alpha_s * state["ts"] + r_slow * (1.0 - alpha_s) * state["dp_prev"]

        noise_t = float(rng.normal(0.0, 0.12))
        temp_pkg = t0 + state["tf"] + state["ts"] + noise_t

        if is_load:
            load_pct = float(np.clip(98.5 + rng.normal(0.0, 0.8), 90.0, 100.0))
            droop = max(0.86, 1.0 - 0.0022 * max(temp_pkg - 55.0, 0.0))
            clock = float(clock_base_mhz * 1.12 * droop + rng.normal(0.0, 18.0))
            power = float(p_load * (0.94 + 0.06 * droop) + rng.normal(0.0, 0.35))
        else:
            load_pct = float(np.clip(3.5 + rng.normal(0.0, 0.6), 0.5, 12.0))
            clock = float(clock_base_mhz * 0.55 + rng.normal(0.0, 25.0))
            power = float(p_idle + rng.normal(0.0, 0.18))

        if mock_kill_switch_spike and k == 65:
            temp_pkg = float(kill_switch_c + 2.0)

        state["dp_prev"] = max(power - p_idle, 0.0)
        core_offsets = np.array([-1.2, 0.6, 1.1, -0.4], dtype=np.float64)
        temp_cores = [float(temp_pkg + off) for off in core_offsets]

        return {
            "temp_pkg_c": float(temp_pkg),
            "temp_cores_c": temp_cores,
            "power_pkg_w": float(max(power, 0.5)),
            "clock_mhz": float(max(clock, 400.0)),
            "cpu_load_pct": load_pct,
        }

    return _sense


def run_dual_pulse_probe(
    laptop_id: str = "LOCAL_LAPTOP",
    cpu_model: str = "Unknown CPU",
    ambient_temp_c: float | None = None,
    clock_base_mhz: float | None = None,
    *,
    surface_confirmed: bool = False,
    surface_description: str | None = None,
    kill_switch_c: float = DEFAULT_KILL_SWITCH_C,
    lhm_url: str = DEFAULT_LHM_URL,
    lhm_timeout_s: float = 1.5,
    mock_mode: bool = False,
    mock_kill_switch_spike: bool = False,
    strict_baseline: bool = False,
    n_workers: int | None = None,
    dt_sleep_override: float | None = None,
    spawn_workers_in_mock: bool = False,
    wait_for_idle_s: float = 0.0,
    max_lhm_consecutive_errors: int = 3,
    sensor_fn: Callable[[int, float, bool], dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
    progress_cb: Callable[[int, str, float, float | None, float], None] | None = None,
    cancel_event: Any | None = None,
) -> TelemetryRun:
    """Execute the 90s 2 Hz Dual-Pulse acquisition protocol with hardware safety guardrails."""
    # 1. Pre-flight flat-surface safety check BEFORE any I/O or process spawn.
    _validate_surface_safety(surface_confirmed=surface_confirmed, surface_description=surface_description)

    if kill_switch_c <= 0.0 or not np.isfinite(kill_switch_c):
        raise ValueError(f"kill_switch_c must be a positive finite temperature, got {kill_switch_c!r}")
    if isinstance(clock_base_mhz, (bool, np.bool_)):
        raise TypeError("clock_base_mhz must be a numeric frequency in MHz (or None), not bool.")

    ambient = float(ambient_temp_c) if ambient_temp_c is not None else 25.0
    inferred_base_clk = (
        float(clock_base_mhz)
        if (clock_base_mhz is not None and np.isfinite(clock_base_mhz) and float(clock_base_mhz) > 0.0)
        else 2500.0
    )
    if clock_base_mhz is None and not mock_mode:
        try:
            freq = psutil.cpu_freq()
            if freq is not None and freq.max and freq.max > 0:
                inferred_base_clk = float(freq.max)
            elif freq is not None and freq.current and freq.current > 0:
                inferred_base_clk = float(freq.current)
        except Exception:
            pass

    run_warnings: list[str] = []
    probe_snap: dict[str, Any] = {}

    if not mock_mode and sensor_fn is None:
        probe_snap = fetch_lhm_snapshot(url=lhm_url, timeout_s=lhm_timeout_s)
        if not probe_snap.get("available", False):
            raise RuntimeError(
                f"LibreHardwareMonitor HTTP API unavailable at {lhm_url} "
                f"({probe_snap.get('error', 'offline')}). On Windows, psutil cannot read CPU package "
                "temperatures directly; please start LibreHardwareMonitor Remote Web Server (port 8085), "
                "import an HWiNFO64/LHM CSV via load_csv_telemetry(), or run with mock_mode=True."
            )
        if cpu_model == "Unknown CPU" and probe_snap.get("cpu_model"):
            cpu_model = str(probe_snap["cpu_model"])

    if sensor_fn is None and mock_mode:
        active_sensor_fn = _default_mock_sensor_factory(
            ambient_temp_c=ambient,
            clock_base_mhz=inferred_base_clk,
            mock_kill_switch_spike=mock_kill_switch_spike,
            kill_switch_c=kill_switch_c,
        )
    else:
        active_sensor_fn = sensor_fn

    # Prime psutil delta counter prior to settle / k=0
    try:
        psutil.cpu_percent(interval=None)
    except Exception:
        pass

    time_s = np.arange(N_SAMPLES, dtype=np.float64) * DT_S
    temp_pkg_arr = np.full(N_SAMPLES, np.nan, dtype=np.float64)
    clock_arr = np.full(N_SAMPLES, np.nan, dtype=np.float64)
    power_raw_arr = np.full(N_SAMPLES, np.nan, dtype=np.float64)
    load_arr = np.full(N_SAMPLES, np.nan, dtype=np.float64)
    raw_core_rows: list[list[float] | None] = [None] * N_SAMPLES

    if dt_sleep_override is not None:
        step_dt = max(float(dt_sleep_override), 0.0)
    else:
        step_dt = 0.0 if mock_mode else DT_S

    should_spawn_workers = (not mock_mode) or spawn_workers_in_mock
    workers_count = _resolve_default_workers(n_workers)
    mp_ctx = mp.get_context("spawn")

    workers: list[Any] = []
    work_event: Any | None = None
    stop_event: Any | None = None
    prev_load = False
    aborted_kill_switch = False
    aborted_user_cancel = False
    kill_switch_time_s: float | None = None
    valid_samples = N_SAMPLES
    baseline_locked = False
    baseline_sigma_c = float("nan")
    consecutive_lhm_errors = 0
    t_origin = time.perf_counter()

    try:
        # Start persistent worker pool BEFORE settle / thermal-wait so worker startup
        # CPU transient never contaminates Phase 0 baseline_lock (k=0..29).
        if should_spawn_workers and workers_count > 0:
            workers, work_event, stop_event = _start_burn_pool(workers_count, mp_ctx)
            if step_dt > 0.0:
                settle_start = time.perf_counter()
                settle_cap = min(2.5, 0.08 * workers_count + 0.5)
                while (time.perf_counter() - settle_start) < settle_cap:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    time.sleep(0.25)
                    if (time.perf_counter() - settle_start) >= 0.8:
                        try:
                            if float(psutil.cpu_percent(interval=None)) < 15.0:
                                break
                        except Exception:
                            pass

        if not mock_mode and sensor_fn is None:
            cool_thresh_c = min(70.0, float(kill_switch_c) - 20.0)
            if float(wait_for_idle_s) > 0.0:
                recent_temps: list[float] = []
                wait_deadline = time.perf_counter() + float(wait_for_idle_s)
                while time.perf_counter() < wait_deadline:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    next_snap = fetch_lhm_snapshot(url=lhm_url, timeout_s=lhm_timeout_s)
                    if next_snap.get("available", False):
                        probe_snap = next_snap
                    cur_t = probe_snap.get("temp_pkg_c")
                    if cur_t is None and probe_snap.get("temp_cores_c"):
                        cur_t = float(np.mean(probe_snap["temp_cores_c"]))
                    cur_ld = probe_snap.get("cpu_load_pct")
                    cur_clk = probe_snap.get("clock_mhz") or inferred_base_clk
                    cur_pwr = probe_snap.get("power_pkg_w")
                    if cur_t is not None and np.isfinite(float(cur_t)):
                        recent_temps.append(float(cur_t))
                        if len(recent_temps) > 6:
                            recent_temps.pop(0)
                    if progress_cb is not None and cur_t is not None:
                        try:
                            progress_cb(-1, "pre_flight_cool", float(cur_t), cur_pwr, float(cur_clk))
                        except Exception:
                            pass
                    temp_ok = cur_t is not None and float(cur_t) < cool_thresh_c
                    load_ok = cur_ld is None or float(cur_ld) < 20.0
                    stable_ok = len(recent_temps) >= 4 and float(np.std(recent_temps)) < 0.75
                    if temp_ok and load_ok and stable_ok:
                        break
                    time.sleep(0.5)

            start_t = probe_snap.get("temp_pkg_c")
            if start_t is not None and float(start_t) >= min(75.0, float(kill_switch_c) - 15.0):
                run_warnings.append(
                    f"Pre-flight CPU temperature elevated at start (T_pkg={float(start_t):.1f}C); "
                    "baseline may be unstable or approach kill-switch early."
                )

        t_origin = time.perf_counter()
        for k in range(N_SAMPLES):
            if cancel_event is not None and cancel_event.is_set():
                _stop_burn_workers(workers, stop_event, immediate_terminate=True, work_event=work_event)
                workers, work_event, stop_event = [], None, None
                aborted_user_cancel = True
                valid_samples = k
                run_warnings.append(f"Probe stopped by user at k={k} (t={float(time_s[k]):.1f}s).")
                break

            if step_dt > 0.0:
                target = t_origin + k * step_dt
                remaining = target - time.perf_counter()
                if remaining > 0.002:
                    time.sleep(remaining - 0.001)
                while time.perf_counter() < target:
                    if cancel_event is not None and cancel_event.is_set():
                        break

            if cancel_event is not None and cancel_event.is_set():
                _stop_burn_workers(workers, stop_event, immediate_terminate=True, work_event=work_event)
                workers, work_event, stop_event = [], None, None
                aborted_user_cancel = True
                valid_samples = k
                run_warnings.append(f"Probe stopped by user at k={k} (t={float(time_s[k]):.1f}s).")
                break

            phase_name, is_load = get_phase_info(k)
            if work_event is not None:
                if is_load and not prev_load:
                    work_event.set()
                elif not is_load and prev_load:
                    work_event.clear()
            prev_load = is_load

            if active_sensor_fn is not None:
                snap = active_sensor_fn(k, float(time_s[k]), is_load)
            else:
                snap = fetch_lhm_snapshot(url=lhm_url, timeout_s=lhm_timeout_s)
                if not snap.get("available", False):
                    consecutive_lhm_errors += 1
                    if consecutive_lhm_errors > int(max_lhm_consecutive_errors):
                        raise RuntimeError(f"Lost LHM connection at k={k}: {snap.get('error')}")
                    run_warnings.append(
                        f"Transient LHM read timeout at k={k} ({consecutive_lhm_errors}/{max_lhm_consecutive_errors}): {snap.get('error')}"
                    )
                    if progress_cb is not None and k > 0 and np.isfinite(temp_pkg_arr[k - 1]):
                        try:
                            progress_cb(
                                k,
                                phase_name,
                                float(temp_pkg_arr[k - 1]),
                                None if np.isnan(power_raw_arr[k - 1]) else float(power_raw_arr[k - 1]),
                                float(clock_arr[k - 1]) if np.isfinite(clock_arr[k - 1]) else inferred_base_clk,
                            )
                        except Exception:
                            pass
                    continue
                consecutive_lhm_errors = 0

            # Extract temperature
            t_pkg = snap.get("temp_pkg_c")
            t_cores_raw = snap.get("temp_cores_c")
            t_cores = (
                [float(v) for v in t_cores_raw if v is not None and np.isfinite(float(v))]
                if t_cores_raw
                else []
            )
            if t_pkg is None or not np.isfinite(float(t_pkg)):
                if t_cores:
                    t_pkg = float(np.mean(t_cores))
                else:
                    raise RuntimeError(f"Missing CPU package temperature at sample k={k}.")
            t_pkg_val = float(t_pkg)

            # Extract clock with psutil fallback
            clk = snap.get("clock_mhz")
            if clk is None or not np.isfinite(float(clk)) or float(clk) <= 0.0:
                try:
                    freq_now = psutil.cpu_freq()
                    clk_val = float(freq_now.current) if (freq_now and freq_now.current) else inferred_base_clk
                except Exception:
                    clk_val = inferred_base_clk
            else:
                clk_val = float(clk)

            # Extract load with psutil fallback
            ld = snap.get("cpu_load_pct")
            if ld is None or not np.isfinite(float(ld)):
                try:
                    ld_val = float(psutil.cpu_percent(interval=None))
                except Exception:
                    ld_val = 100.0 if is_load else 5.0
            else:
                ld_val = float(np.clip(float(ld), 0.0, 100.0))

            pwr = snap.get("power_pkg_w") if snap.get("power_pkg_w") is not None else snap.get("power_w")
            pwr_val = float(pwr) if (pwr is not None and np.isfinite(float(pwr))) else np.nan

            temp_pkg_arr[k] = t_pkg_val
            clock_arr[k] = clk_val
            load_arr[k] = ld_val
            power_raw_arr[k] = pwr_val
            raw_core_rows[k] = t_cores if t_cores else None

            if progress_cb is not None:
                try:
                    progress_cb(
                        k,
                        phase_name,
                        t_pkg_val,
                        None if np.isnan(pwr_val) else float(pwr_val),
                        clk_val,
                    )
                except Exception:
                    pass

            # Hard kill-switch evaluation (max over package + all cores)
            t_check = max([t_pkg_val] + t_cores)
            if t_check >= kill_switch_c:
                _stop_burn_workers(workers, stop_event, immediate_terminate=True, work_event=work_event)
                workers, work_event, stop_event = [], None, None
                aborted_kill_switch = True
                kill_switch_time_s = float(time_s[k])
                valid_samples = k + 1
                run_warnings.append(
                    f"Hard kill-switch triggered at k={k} (t={kill_switch_time_s:.1f}s, T_max={t_check:.1f}C >= {kill_switch_c:.1f}C)."
                )
                break

            # Evaluate Baseline Lock at end of Phase 0 (k == 29)
            if k == 29:
                finite_p0 = temp_pkg_arr[:30]
                finite_p0 = finite_p0[np.isfinite(finite_p0)]
                if finite_p0.size > 0:
                    baseline_locked, baseline_sigma_c = check_baseline_lock(finite_p0, threshold_c=0.5)
                else:
                    baseline_locked, baseline_sigma_c = False, float("nan")
                if not baseline_locked:
                    msg = f"Baseline lock unstable (sigma={baseline_sigma_c:.3f}C >= 0.500C)."
                    if strict_baseline:
                        raise RuntimeError(msg)
                    run_warnings.append(msg)
    finally:
        _stop_burn_workers(workers, stop_event, immediate_terminate=True, work_event=work_event)

    wall_elapsed_s = time.perf_counter() - t_origin

    if np.isnan(baseline_sigma_c):
        finite_idle = temp_pkg_arr[: min(30, valid_samples)]
        finite_idle = finite_idle[np.isfinite(finite_idle)]
        if finite_idle.size > 0:
            baseline_locked, baseline_sigma_c = check_baseline_lock(finite_idle, threshold_c=0.5)
        else:
            baseline_locked, baseline_sigma_c = False, float("nan")

    # Resolve power array and power_source
    valid_pwr = power_raw_arr[:valid_samples]
    if np.all(np.isfinite(valid_pwr)) and np.any(valid_pwr > 0.0):
        power_arr = power_raw_arr
        power_source = "synthetic" if (mock_mode and sensor_fn is None) else "sensor"
    else:
        power_arr = np.full(N_SAMPLES, np.nan, dtype=np.float64)
        power_arr[:valid_samples] = compute_power_proxy(
            load_arr[:valid_samples],
            clock_arr[:valid_samples],
            clock_base_mhz=inferred_base_clk,
        )
        power_source = "synthetic" if (mock_mode and sensor_fn is None) else "proxy"
        if power_source == "proxy":
            run_warnings.append("Package power sensor missing/incomplete; using compute_power_proxy().")

    # Assemble temp_cores_c (180, M) padded with NaN if aborted/missing
    core_counts = [len(row) for row in raw_core_rows[:valid_samples] if row is not None]
    if core_counts:
        n_cores = max(core_counts)
        temp_cores_arr: Optional[np.ndarray] = np.full((N_SAMPLES, n_cores), np.nan, dtype=np.float64)
        for k in range(valid_samples):
            row = raw_core_rows[k]
            if row:
                cnt = min(len(row), n_cores)
                temp_cores_arr[k, :cnt] = row[:cnt]
    else:
        temp_cores_arr = None

    if mock_mode and sensor_fn is None:
        data_origin = "MOCK_SIMULATED"
    elif sensor_fn is not None:
        data_origin = "LIVE_INJECTED_SENSOR"
    else:
        data_origin = "LIVE_LHM_SENSOR"

    out_meta: dict[str, Any] = dict(metadata) if metadata else {}
    out_meta.update(
        {
            "laptop_id": out_meta.get("laptop_id", laptop_id),
            "cpu_model": out_meta.get("cpu_model", cpu_model),
            "ambient_temp_c": out_meta.get("ambient_temp_c", ambient),
            "surface_confirmed": True,
            "surface_description": surface_description,
            "baseline_sigma_c": float(baseline_sigma_c),
            "baseline_locked": bool(baseline_locked),
            "power_source": power_source,
            "aborted_kill_switch": bool(aborted_kill_switch),
            "aborted_user_cancel": bool(aborted_user_cancel),
            "kill_switch_time_s": kill_switch_time_s,
            "valid_samples": int(valid_samples),
            "clock_base_mhz_used": float(inferred_base_clk),
            "wall_elapsed_s": float(wall_elapsed_s),
            "workers_used": int(workers_count if should_spawn_workers else 0),
            "data_origin": out_meta.get("data_origin", data_origin),
            "warnings": run_warnings,
        }
    )

    return TelemetryRun(
        time_s=time_s,
        temp_pkg_c=temp_pkg_arr,
        temp_cores_c=temp_cores_arr,
        clock_mhz=clock_arr,
        power_w=power_arr,
        cpu_load_pct=load_arr,
        metadata=out_meta,
    )


def _decode_csv_bytes(raw_bytes: bytes) -> str:
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        text = raw_bytes.decode("utf-8-sig", errors="replace")
    else:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = raw_bytes.decode("cp1252")
            except UnicodeDecodeError:
                text = raw_bytes.decode("latin1", errors="replace")
    return text.replace("\ufeff", "").replace("Â°", "°").replace("\ufffd", "°")


def _sniff_delimiter(lines: list[str]) -> str:
    sample_lines = [ln for ln in lines[:6] if ln.strip()]
    best_delim = ","
    best_score = (-1, -1)
    for delim in (",", ";", "\t"):
        rows = list(csv.reader(sample_lines, delimiter=delim))
        counts = [len(r) for r in rows]
        if not counts or counts[0] < 2:
            continue
        consistent = sum(1 for c in counts if c == counts[0])
        score = (consistent, counts[0])
        # Prefer ';' if comma decimals appear in data rows
        if delim == ";" and len(rows) >= 2 and any(re.search(r"\d+,\d+", cell) for cell in rows[-1]):
            score = (consistent + 1, counts[0])
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def _parse_csv_timestamp(raw_ts: str) -> tuple[float | None, bool]:
    """Return ``(timestamp_seconds, is_numeric_elapsed)`` or ``(None, False)`` if invalid."""
    s = raw_ts.strip().strip('"').strip()
    if not s:
        return None, False

    # Pure numeric elapsed seconds (ignore YYYYMMDD integer strings)
    s_num = s.replace(",", ".") if ("," in s and "." not in s and ":" not in s) else s
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s_num) and not re.fullmatch(r"(?:19|20)\d{6}", s_num):
        return float(s_num), True

    # Normalize regional comma subseconds e.g. 13:05:58,138 -> 13:05:58.138
    s_norm = re.sub(r"(\d{1,2}:\d{2}:\d{2}),(\d{1,6})", r"\1.\2", s)

    fast_formats = (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%d.%m.%Y %H:%M:%S.%f",
        "%d.%m.%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S.%f",
        "%d/%m/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M:%S.%f",
        "%m/%d/%Y %H:%M:%S",
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
    )
    for fmt in fast_formats:
        try:
            dt = datetime.strptime(s_norm, fmt)
            return dt.timestamp(), False
        except ValueError:
            continue

    try:
        dt = datetime.fromisoformat(s_norm)
        return dt.timestamp(), False
    except ValueError:
        pass

    time_only_formats = (
        "%H:%M:%S.%f",
        "%H:%M:%S",
        "%I:%M:%S.%f %p",
        "%I:%M:%S %p",
    )
    for fmt in time_only_formats:
        try:
            dt = datetime.strptime(s_norm, fmt)
            secs = dt.hour * 3600.0 + dt.minute * 60.0 + dt.second + dt.microsecond / 1e6
            return secs, False
        except ValueError:
            continue

    # Last resort via pandas only if string looks date/time-like (avoid footer text slowness)
    if re.search(r"\d{1,2}:\d{2}", s_norm):
        try:
            ts = pd.to_datetime(s_norm, dayfirst=True, errors="raise")
            return float(ts.timestamp()), False
        except Exception:
            return None, False

    return None, False


def _parse_csv_float(cell: str, delimiter: str) -> float:
    s = cell.strip().strip('"').strip()
    if not s or s.lower() in {"-", "--", "n/a", "na", "nan", "null", "yes", "no"}:
        return float("nan")
    # Strip trailing unit suffixes if present
    s = re.sub(r"\s*(?:°?[cf]|w|mhz|ghz|%)\s*$", "", s, flags=re.IGNORECASE).strip()
    if "," in s and "." in s:
        if s.rfind(".") > s.rfind(","):
            s = s.replace(",", "")
        else:
            s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        if delimiter == "," and re.fullmatch(r"\d{1,3}(,\d{3})+", s):
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    try:
        val = float(s)
        return val if np.isfinite(val) else float("nan")
    except ValueError:
        return float("nan")


def _is_excluded_csv_col(name: str, path: str | None = None) -> bool:
    low = f"{name} {path or ''}".lower()
    if path is not None:
        p_low = path.lower()
        if not re.match(r"^/(?:intel|amd)?cpu/", p_low):
            return True
    return any(tok in low for tok in _CSV_EXCLUSION_KEYWORDS)


def _select_csv_columns(
    names: list[str],
    paths: list[str] | None,
) -> dict[str, Any]:
    """Identify CPU temperature, core temps, power, clock, and load column indices."""
    pkg_temp_idx: int | None = None
    core_temp_cols: list[tuple[int, int]] = []  # (core_idx, col_idx)
    power_idx: int | None = None
    clock_indices: list[int] = []
    clock_is_ghz: dict[int, bool] = {}
    temp_is_f: dict[int, bool] = {}
    load_idx: int | None = None
    core_load_indices: list[int] = []

    eligible: list[tuple[int, str, str, str]] = []
    for i, raw_name in enumerate(names):
        name_low = raw_name.strip().lower()
        path_low = paths[i].strip().lower() if paths is not None and i < len(paths) else ""
        if name_low in {"date", "time", "timestamp", "time_s", "elapsed", "elapsed_s"}:
            continue
        if _is_excluded_csv_col(name_low, path_low if paths is not None else None):
            continue
        eligible.append((i, name_low, path_low, raw_name))
        clock_is_ghz[i] = "[ghz]" in name_low or " ghz" in name_low
        temp_is_f[i] = "[°f]" in name_low or "[f]" in name_low

    if paths is not None:
        # LHM 2-row CSV disambiguation by path category
        temp_cands = [(i, n) for i, n, p, _ in eligible if "/temperature/" in p]
        power_cands = [(i, n) for i, n, p, _ in eligible if "/power/" in p]
        clock_cands = [(i, n) for i, n, p, _ in eligible if "/clock/" in p]
        load_cands = [(i, n) for i, n, p, _ in eligible if "/load/" in p]

        for tokens in (("cpu package",), ("tctl/tdie",), ("package",), ("cpu die",), ("core max",)):
            for i, n in temp_cands:
                if any(tok in n for tok in tokens):
                    pkg_temp_idx = i
                    break
            if pkg_temp_idx is not None:
                break

        for i, n in temp_cands:
            if any(bad in n for bad in ("package", "tctl", "tdie", "average", "avg", "max")):
                continue
            m = _CORE_INDEX_RE.search(n)
            if m:
                core_temp_cols.append((int(m.group(1)), i))

        for tokens in (("cpu package",), ("ppt",), ("package",), ("cpu cores", "ia cores")):
            for i, n in power_cands:
                if any(tok in n for tok in tokens):
                    power_idx = i
                    break
            if power_idx is not None:
                break

        for i, n in clock_cands:
            if _CORE_INDEX_RE.search(n) or "cpu core" in n:
                clock_indices.append(i)
        if not clock_indices:
            clock_indices = [i for i, _ in clock_cands]

        for tokens in (("cpu total",), ("total cpu",), ("total cpu utility",), ("cpu utility",)):
            for i, n in load_cands:
                if any(tok in n for tok in tokens):
                    load_idx = i
                    break
            if load_idx is not None:
                break
        if load_idx is None:
            core_load_indices = [i for i, n in load_cands if _CORE_INDEX_RE.search(n)]
            if not core_load_indices:
                core_load_indices = [i for i, _ in load_cands]
    else:
        # HWiNFO64 or generic single-header CSV
        # Temperature package
        for tokens in (
            ("temp_pkg_c",),
            ("cpu package",),
            ("tctl/tdie",),
            ("cpu die (average)", "cpu die"),
            ("core max",),
            ("core temperatures (avg)",),
            ("cpu temperature", "cpu temp"),
        ):
            for i, n, _, _ in eligible:
                if any(tok in n for tok in tokens) and not any(
                    bad in n for bad in ("clock", "power", "usage", "utility", "load", "mhz", "ghz", "[w]", "[%]")
                ):
                    pkg_temp_idx = i
                    break
            if pkg_temp_idx is not None:
                break

        # Core temperatures
        for i, n, _, _ in eligible:
            if any(bad in n for bad in ("clock", "power", "usage", "utility", "load", "mhz", "ghz", "[w]", "[%]", "average", "avg", "max", "package")):
                continue
            is_temp_col = ("[°c]" in n or "[c]" in n or "[°f]" in n or "temp" in n)
            m = _CORE_INDEX_RE.search(n)
            if is_temp_col and m:
                core_temp_cols.append((int(m.group(1)), i))

        # Power
        for tokens in (
            ("power_w",),
            ("cpu package power",),
            ("cpu ppt",),
            ("package power",),
            ("cpu power",),
            ("ia cores power",),
        ):
            for i, n, _, _ in eligible:
                if any(tok in n for tok in tokens) and not any(
                    bad in n for bad in ("temp", "[°c]", "[°f]", "clock", "mhz", "ghz", "usage", "utility", "[%]")
                ):
                    power_idx = i
                    break
            if power_idx is not None:
                break
        if power_idx is None:
            for i, n, _, _ in eligible:
                if (
                    ("cpu package" in n or "package" in n)
                    and ("[w]" in n or " watt" in n or n.endswith(" w"))
                    and not any(
                        bad in n for bad in ("temp", "[°c]", "[c]", "[°f]", "[f]", "clock", "mhz", "ghz", "usage", "utility", "load", "[%]")
                    )
                ):
                    power_idx = i
                    break

        # Clock (prefer standard clocks over effective clocks if both exist)
        for tokens in (("clock_mhz",), ("core clocks (avg)",), ("cpu clock",), ("core clock",)):
            for i, n, _, _ in eligible:
                if any(tok in n for tok in tokens) and "effective" not in n:
                    clock_indices = [i]
                    break
            if clock_indices:
                break
        if not clock_indices:
            std_core_clks = [
                i
                for i, n, _, _ in eligible
                if ("clock" in n or "[mhz]" in n or "[ghz]" in n)
                and (_CORE_INDEX_RE.search(n) or "cpu" in n)
                and "effective" not in n
            ]
            if std_core_clks:
                clock_indices = std_core_clks
            else:
                clock_indices = [
                    i
                    for i, n, _, _ in eligible
                    if ("clock" in n or "[mhz]" in n or "[ghz]" in n) and (_CORE_INDEX_RE.search(n) or "cpu" in n)
                ]

        # CPU load
        for tokens in (
            ("cpu_load_pct",),
            ("total cpu usage",),
            ("total cpu utility",),
            ("cpu total",),
            ("cpu usage",),
            ("cpu utility",),
            ("cpu utilization",),
        ):
            for i, n, _, _ in eligible:
                if any(tok in n for tok in tokens):
                    load_idx = i
                    break
            if load_idx is not None:
                break
        if load_idx is None:
            core_load_indices = [
                i
                for i, n, _, _ in eligible
                if ("usage" in n or "load" in n or "utility" in n or "[%]" in n) and _CORE_INDEX_RE.search(n)
            ]

    core_temp_cols.sort(key=lambda item: (item[0], item[1]))
    return {
        "pkg_temp_idx": pkg_temp_idx,
        "core_temp_indices": [idx for _, idx in core_temp_cols],
        "power_idx": power_idx,
        "clock_indices": clock_indices,
        "clock_is_ghz": clock_is_ghz,
        "temp_is_f": temp_is_f,
        "load_idx": load_idx,
        "core_load_indices": core_load_indices,
    }


def load_csv_telemetry(
    csv_path: str | Path | io.IOBase,
    clock_base_mhz: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> TelemetryRun:
    """Load HWiNFO64, LibreHardwareMonitor, or generic CSV telemetry onto the 2 Hz N=180 grid."""
    if isinstance(clock_base_mhz, (bool, np.bool_)):
        raise TypeError("clock_base_mhz must be a numeric frequency in MHz (or None), not bool.")
    if hasattr(csv_path, "read"):
        if hasattr(csv_path, "seekable") and csv_path.seekable():
            try:
                csv_path.seek(0)
            except (OSError, ValueError):
                pass
        raw = csv_path.read()
        if isinstance(raw, bytes):
            text = _decode_csv_bytes(raw)
        else:
            text = str(raw).replace("\ufeff", "").replace("Â°", "°").replace("\ufffd", "°")
    else:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Telemetry CSV not found: {path}")
        text = _decode_csv_bytes(path.read_bytes())

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError("CSV telemetry must contain a header and at least 2 data rows.")

    delimiter = _sniff_delimiter(lines)
    parsed_rows = list(csv.reader(lines, delimiter=delimiter))
    if len(parsed_rows) < 3:
        raise ValueError("CSV telemetry has insufficient parsed rows.")

    # Strip trailing empty column produced by HWiNFO64 trailing delimiter
    if parsed_rows[0] and parsed_rows[0][-1].strip() == "":
        if all((len(r) == 0 or len(r) < len(parsed_rows[0]) or r[-1].strip() == "") for r in parsed_rows[:5]):
            parsed_rows = [r[:-1] if len(r) == len(parsed_rows[0]) and r[-1].strip() == "" else r for r in parsed_rows]

    # Detect LHM 2-row header (path row + name row in either order)
    row0_paths = sum(1 for c in parsed_rows[0][1:] if _LHM_PATH_RE.match(c.strip()))
    row1_paths = sum(1 for c in parsed_rows[1][1:] if _LHM_PATH_RE.match(c.strip()))

    paths: list[str] | None = None
    if row0_paths >= 1:
        paths = [c.strip() for c in parsed_rows[0]]
        names = [c.strip() for c in parsed_rows[1]]
        data_rows = parsed_rows[2:]
        data_origin = "csv_lhm"
    elif row1_paths >= 1:
        names = [c.strip() for c in parsed_rows[0]]
        paths = [c.strip() for c in parsed_rows[1]]
        data_rows = parsed_rows[2:]
        data_origin = "csv_lhm"
    else:
        names = [c.strip() for c in parsed_rows[0]]
        data_rows = parsed_rows[1:]
        joined_hdr = " ".join(names).lower()
        if ("date" in joined_hdr and "time" in joined_hdr) or any(
            u in joined_hdr for u in ("[°c]", "[mhz]", "[ghz]", "[w]", "[%]")
        ):
            data_origin = "csv_hwinfo"
        else:
            data_origin = "csv_generic"

    # Identify time columns
    lower_names = [n.lower() for n in names]
    date_col = lower_names.index("date") if "date" in lower_names else None
    time_col: int | None = None
    for candidate in ("time_s", "elapsed_s", "elapsed", "timestamp", "time"):
        if candidate in lower_names:
            time_col = lower_names.index(candidate)
            break
    if time_col is None:
        time_col = 0

    col_map = _select_csv_columns(names, paths)
    if col_map["pkg_temp_idx"] is None and not col_map["core_temp_indices"]:
        raise ValueError("No valid CPU temperature column found in CSV telemetry.")

    header_prefix = [c.strip().lower() for c in names[: min(3, len(names))]]
    path_prefix = [c.strip().lower() for c in paths[: min(3, len(paths))]] if paths else None

    raw_times: list[float] = []
    is_numeric_flags: list[bool] = []
    valid_rows: list[list[str]] = []

    for row in data_rows:
        if not row or not any(cell.strip() for cell in row):
            continue
        row_prefix = [c.strip().lower() for c in row[: min(3, len(row))]]
        if row_prefix == header_prefix or (path_prefix is not None and row_prefix == path_prefix):
            continue
        if row[0].strip().lower() in {"date", "time", "timestamp", "time_s", "elapsed_s"}:
            continue
        if len(row) <= time_col:
            continue

        if date_col is not None and date_col < len(row) and date_col != time_col:
            ts_str = f"{row[date_col].strip()} {row[time_col].strip()}".strip()
        else:
            ts_str = row[time_col].strip()

        ts_val, is_num = _parse_csv_timestamp(ts_str)
        if ts_val is None:
            # Drops HWiNFO64 hardware summary footer rows cleanly
            continue
        raw_times.append(ts_val)
        is_numeric_flags.append(is_num)
        valid_rows.append(row)

    if len(valid_rows) < 2:
        raise ValueError("CSV telemetry contains fewer than 2 valid timestamped data rows.")

    t_arr = np.asarray(raw_times, dtype=np.float64)
    # Midnight rollover for time-only logs
    if not all(is_numeric_flags):
        if np.max(t_arr) < 86400.0 and np.any(t_arr >= 79200.0) and np.any(t_arr <= 7200.0) and not np.any((t_arr > 7200.0) & (t_arr < 79200.0)):
            t_arr = np.where(t_arr <= 7200.0, t_arr + 86400.0, t_arr)
        else:
            rollover_offset = 0.0
            adjusted = np.empty_like(t_arr)
            adjusted[0] = t_arr[0]
            for idx in range(1, t_arr.size):
                if (t_arr[idx] + rollover_offset) - adjusted[idx - 1] < -43200.0:
                    rollover_offset += 86400.0
                adjusted[idx] = t_arr[idx] + rollover_offset
            t_arr = adjusted

    csv_warnings: list[str] = []
    if np.any(np.diff(t_arr) < 0.0):
        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        valid_rows = [valid_rows[i] for i in order]
        csv_warnings.append("unsorted_timestamps_sorted")

    if all(is_numeric_flags) and 0.0 <= t_arr[0] <= 2.0:
        t_rel = t_arr.copy()
    else:
        t_rel = t_arr - t_arr[0]

    if t_rel[-1] <= t_rel[0]:
        raise ValueError("CSV timestamps have zero time span.")

    csv_duration_s = float(t_rel[-1] - t_rel[0])
    if csv_duration_s < 80.0:
        csv_warnings.append(f"short_csv_duration_{csv_duration_s:.1f}s")

    def _extract_col_series(col_idx: int) -> np.ndarray:
        vals = np.full(len(valid_rows), np.nan, dtype=np.float64)
        for r_i, row in enumerate(valid_rows):
            if col_idx < len(row):
                vals[r_i] = _parse_csv_float(row[col_idx], delimiter)
        if col_map["temp_is_f"].get(col_idx, False):
            vals = (vals - 32.0) * (5.0 / 9.0)
        return vals

    # Extract raw core temps
    core_cols_raw = [_extract_col_series(idx) for idx in col_map["core_temp_indices"]]
    if col_map["pkg_temp_idx"] is not None:
        pkg_raw = _extract_col_series(col_map["pkg_temp_idx"])
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pkg_raw = np.nanmean(np.column_stack(core_cols_raw), axis=1)

    if col_map["clock_indices"]:
        clk_stack = []
        for idx in col_map["clock_indices"]:
            arr = _extract_col_series(idx)
            if col_map["clock_is_ghz"].get(idx, False):
                arr = arr * 1000.0
            clk_stack.append(arr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            clock_raw = np.nanmean(np.column_stack(clk_stack), axis=1)
    else:
        clock_raw = np.full(len(valid_rows), np.nan, dtype=np.float64)

    if col_map["load_idx"] is not None:
        load_raw = _extract_col_series(col_map["load_idx"])
    elif col_map["core_load_indices"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            load_raw = np.nanmean(
                np.column_stack([_extract_col_series(idx) for idx in col_map["core_load_indices"]]),
                axis=1,
            )
    else:
        load_raw = np.full(len(valid_rows), np.nan, dtype=np.float64)

    power_raw = (
        _extract_col_series(col_map["power_idx"])
        if col_map["power_idx"] is not None
        else np.full(len(valid_rows), np.nan, dtype=np.float64)
    )

    # Collapse duplicate timestamps via finite nanmean
    unique_t, inv = np.unique(t_rel, return_inverse=True)
    if unique_t.size < t_rel.size:
        csv_warnings.append("duplicate_timestamps_aggregated")

        def _collapse(arr: np.ndarray) -> np.ndarray:
            out = np.full(unique_t.size, np.nan, dtype=np.float64)
            for g in range(unique_t.size):
                grp = arr[inv == g]
                fin = grp[np.isfinite(grp)]
                if fin.size > 0:
                    out[g] = float(np.mean(fin))
            return out

        pkg_raw = _collapse(pkg_raw)
        core_cols_raw = [_collapse(c) for c in core_cols_raw]
        clock_raw = _collapse(clock_raw)
        load_raw = _collapse(load_raw)
        power_raw = _collapse(power_raw)
        t_src = unique_t
    else:
        t_src = t_rel

    time_grid = np.arange(N_SAMPLES, dtype=np.float64) * DT_S

    def _interp_channel(arr: np.ndarray) -> np.ndarray | None:
        mask = np.isfinite(arr)
        if not np.any(mask):
            return None
        return np.interp(time_grid, t_src[mask], arr[mask])

    temp_pkg_c = _interp_channel(pkg_raw)
    if temp_pkg_c is None:
        raise ValueError("CPU package temperature column contains no finite numeric values.")

    interp_cores = [c for c in (_interp_channel(col) for col in core_cols_raw) if c is not None]
    temp_cores_c: Optional[np.ndarray] = np.column_stack(interp_cores) if interp_cores else None

    clock_mhz = _interp_channel(clock_raw)
    if clock_mhz is None:
        fallback_clk = (
            float(clock_base_mhz)
            if (clock_base_mhz is not None and np.isfinite(clock_base_mhz) and float(clock_base_mhz) > 0.0)
            else 2000.0
        )
        clock_mhz = np.full(N_SAMPLES, fallback_clk, dtype=np.float64)
        csv_warnings.append("clock_column_missing_filled_default")

    cpu_load_pct = _interp_channel(load_raw)
    if cpu_load_pct is None:
        cpu_load_pct = np.zeros(N_SAMPLES, dtype=np.float64)
        csv_warnings.append("cpu_load_column_missing_filled_zero")
    else:
        cpu_load_pct = np.clip(cpu_load_pct, 0.0, 100.0)

    pwr_mask = np.isfinite(power_raw)
    if int(np.sum(pwr_mask)) >= 2 and float(np.nanmax(power_raw)) > 0.0:
        power_w = np.maximum(np.interp(time_grid, t_src[pwr_mask], power_raw[pwr_mask]), 0.0)
        power_source = "sensor"
    else:
        power_w = compute_power_proxy(cpu_load_pct, clock_mhz, clock_base_mhz=clock_base_mhz)
        power_source = "proxy"
        csv_warnings.append("power_column_missing_using_proxy")

    if clock_base_mhz is not None and np.isfinite(clock_base_mhz) and float(clock_base_mhz) > 0.0:
        clock_base_used = float(clock_base_mhz)
    else:
        pos_clk = clock_mhz[clock_mhz > 0.0]
        clock_base_used = float(np.median(pos_clk)) if pos_clk.size > 0 else 0.0

    baseline_locked, baseline_sigma_c = check_baseline_lock(temp_pkg_c[:30], threshold_c=0.5)

    out_meta: dict[str, Any] = dict(metadata) if metadata else {}
    out_meta.update(
        {
            "laptop_id": out_meta.get("laptop_id", "CSV_IMPORT"),
            "cpu_model": out_meta.get("cpu_model", "Unknown CPU"),
            "ambient_temp_c": out_meta.get("ambient_temp_c", None),
            "surface_confirmed": out_meta.get("surface_confirmed", True),
            "baseline_sigma_c": float(baseline_sigma_c),
            "baseline_locked": bool(baseline_locked),
            "power_source": power_source,
            "aborted_kill_switch": bool(out_meta.get("aborted_kill_switch", False)),
            "kill_switch_time_s": out_meta.get("kill_switch_time_s", None),
            "data_origin": out_meta.get("data_origin", data_origin),
            "clock_base_mhz_used": clock_base_used,
            "csv_duration_s": csv_duration_s,
            "warnings": csv_warnings,
        }
    )

    return TelemetryRun(
        time_s=time_grid,
        temp_pkg_c=temp_pkg_c,
        temp_cores_c=temp_cores_c,
        clock_mhz=clock_mhz,
        power_w=power_w,
        cpu_load_pct=cpu_load_pct,
        metadata=out_meta,
    )
