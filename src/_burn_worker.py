"""Pure-stdlib Windows ``spawn``-safe CPU burn workers.

Intentionally imports NOTHING outside Python's standard library so spawned child
processes never load NumPy, SciPy, scikit-learn, Pandas, Matplotlib, or OpenBLAS.
"""

from __future__ import annotations

from typing import Any


def _cpu_burn_worker(stop_event: Any) -> None:
    """Legacy single-phase CPU stress loop checking ``stop_event`` periodically."""
    x = 1.000001
    while not stop_event.is_set():
        for _ in range(25_000):
            x = (x * 1.0000001 + 0.0000003) % 1_000_000_000.0
            if x < 0.0:
                break
        if stop_event.is_set():
            break


def _burn_worker_loop(work_event: Any, stop_event: Any) -> None:
    """Persistent CPU burn worker controlled by ``work_event`` and ``stop_event``."""
    x = 1.000001
    while not stop_event.is_set():
        if not work_event.is_set():
            work_event.wait(0.05)
            continue
        for _ in range(25_000):
            x = (x * 1.0000001 + 0.0000003) % 1_000_000_000.0
            if x < 0.0:
                break
        if stop_event.is_set() or not work_event.is_set():
            continue
