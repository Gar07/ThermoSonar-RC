"""ThermoSonar-RC Desktop GUI & Automated Thermal Diagnostic CLI.

Author: Gilbert Aldrich Rumahorbo (Gar2007 / @Gar07)
License: MIT (bundled LibreHardwareMonitor distributed under MPL-2.0)

Launch without arguments (or double-click ``ThermoSonar-RC.exe`` / ``ThermoSonar-RC.bat``)
for the Interactive Desktop GUI, or pass ``--mode selfcheck|setup-lhm|live|csv|eval|repaste|compare``.
"""

from __future__ import annotations

import os

# CRITICAL: Set single-thread BLAS env vars BEFORE importing NumPy/SciPy/OpenBLAS
# and call freeze_support() immediately on Windows frozen EXEs so spawned
# pure-stdlib burn workers never allocate multi-threaded OpenBLAS memory arenas.
for _blas_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import multiprocessing as mp

if __name__ == "__main__":
    mp.freeze_support()

import argparse
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import Any
import warnings
import webbrowser

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*probability.*deprecated.*",
)

_CLASS_NAMES: tuple[str, ...] = (
    "Optimal",
    "Airflow_Bottleneck",
    "TIM_Degraded",
    "Compound_Critical",
)
_LABEL_CHOICES: list[str] = ["(Auto / Unlabeled)", *_CLASS_NAMES]
_PROFILE_CHOICES: tuple[str, ...] = ("auto", "desktop", "laptop", "raw")
_DEFAULT_LHM_URL: str = "http://localhost:8085/data.json"
_DEFAULT_KILL_SWITCH_C: float = 95.0


def _open_path_in_browser_or_explorer(path: Path) -> None:
    try:
        if path.is_file() and path.suffix.lower() in {".html", ".htm"}:
            webbrowser.open(path.resolve().as_uri())
        elif sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            webbrowser.open(path.resolve().as_uri())
    except Exception:
        pass


def _run_cli(args: argparse.Namespace) -> int:
    try:
        from src.lhm_manager import ensure_lhm_extracted_and_configured
        from src.probe import N_SAMPLES
        from src.real_runner import (
            execute_multi_device_comparison,
            execute_real_world_test,
            execute_repaste_comparison,
            resolve_workspace_root,
            run_readiness_selfcheck,
        )
        from src.run_experiments import run_real_experiments

        root = resolve_workspace_root()
        data_dir = args.data_dir or (root / "data" / "real")
        out_dir = args.out_dir or (root / "outputs" / "real")
        clean_label = "" if args.label in {"", "(Auto / Unlabeled)"} else args.label

        if args.mode == "setup-lhm":
            info = ensure_lhm_extracted_and_configured(root)
            print(json.dumps(info, indent=2))
            return 0 if info.get("exe_ready") else 1

        if args.mode == "selfcheck":
            res = run_readiness_selfcheck(
                lhm_url=args.lhm_url,
                verify_workers=bool(args.verify_workers),
            )
            print(json.dumps(res, indent=2))
            return 0 if res.get("ready") else 1

        if args.mode == "live":
            if not args.surface_confirmed:
                print(
                    "ERROR: Wajib menyertakan flag --surface-confirmed untuk konfirmasi laptop "
                    "diletakkan di permukaan keras rata (bukan kain/kasur/mousepad).",
                    file=sys.stderr,
                )
                return 2

            def _cli_progress(k: int, phase: str, t_pkg: float, pwr: float | None, clk: float) -> None:
                pwr_str = f"{pwr:.1f}W" if pwr is not None else "proxy"
                if k < 0:
                    print(
                        f"[PRE ] {phase:<14s} | T_pkg={t_pkg:5.1f} C | Power={pwr_str} | "
                        "Menunggu suhu stabil & idle (< 70 C)...",
                        flush=True,
                    )
                    return
                if k % 10 == 0 or k == N_SAMPLES - 1:
                    print(
                        f"[{k + 1:3d}/{N_SAMPLES}] {phase:<14s} | T_pkg={t_pkg:5.1f} C | "
                        f"Power={pwr_str} | Clock={clk:6.0f} MHz",
                        flush=True,
                    )

            res = execute_real_world_test(
                source="live",
                laptop_id=args.laptop_id,
                cpu_model=args.cpu_model,
                label=clean_label,
                ambient_temp_c=args.ambient,
                clock_base_mhz=args.clock_base,
                surface_confirmed=True,
                kill_switch_c=args.kill_switch,
                lhm_url=args.lhm_url,
                repaste_pair_id=args.repaste_pair_id,
                repaste_stage=args.repaste_stage,
                notes=args.notes,
                data_dir=data_dir,
                out_dir=out_dir,
                mock_mode=args.mock,
                n_workers=args.workers,
                wait_for_idle_s=max(0.0, float(args.wait_idle)),
                device_profile=args.device_profile,
                progress_cb=_cli_progress,
            )
            print(json.dumps({k: v for k, v in res.items() if k != "real_summary"}, indent=2))
            if not args.no_browser:
                _open_path_in_browser_or_explorer(Path(res["html_report"]))
            return 0

        if args.mode == "csv":
            if args.csv is None:
                print("ERROR: --csv wajib diisi pada --mode csv.", file=sys.stderr)
                return 2
            if not Path(args.csv).is_file():
                print(
                    f"ERROR: File CSV tidak ditemukan: {args.csv}\n"
                    "Pastikan path mengarah ke file log CSV HWiNFO64 / LHM yang ada.",
                    file=sys.stderr,
                )
                return 2
            res = execute_real_world_test(
                source="csv",
                csv_path=args.csv,
                laptop_id=args.laptop_id,
                cpu_model=args.cpu_model,
                label=clean_label,
                ambient_temp_c=args.ambient,
                clock_base_mhz=args.clock_base,
                surface_confirmed=True,
                repaste_pair_id=args.repaste_pair_id,
                repaste_stage=args.repaste_stage,
                notes=args.notes,
                data_dir=data_dir,
                out_dir=out_dir,
                device_profile=args.device_profile,
            )
            print(json.dumps({k: v for k, v in res.items() if k != "real_summary"}, indent=2))
            if not args.no_browser:
                _open_path_in_browser_or_explorer(Path(res["html_report"]))
            return 0

        if args.mode == "eval":
            meta_path = args.real_metadata or (data_dir / "metadata.csv")
            if not Path(meta_path).is_file():
                print(
                    f"ERROR: File metadata riil belum ada: {meta_path}\n"
                    "Jalankan minimal 1 uji --mode live atau --mode csv terlebih dahulu.",
                    file=sys.stderr,
                )
                return 2
            summary = run_real_experiments(meta_path, output_dir=out_dir)
            print(json.dumps(summary, indent=2))
            return 0

        if args.mode == "repaste":
            if args.before is None or args.after is None:
                print("ERROR: --before dan --after wajib diisi pada --mode repaste.", file=sys.stderr)
                return 2
            missing = [str(p) for p in (args.before, args.after) if not Path(p).is_file()]
            if missing:
                print(
                    f"ERROR: File CSV repaste tidak ditemukan: {', '.join(missing)}\n"
                    "Pastikan kedua path --before dan --after mengarah ke file .csv yang valid.",
                    file=sys.stderr,
                )
                return 2
            out_html = args.out or (out_dir / "reports" / "repaste_comparison.html")
            rep = execute_repaste_comparison(
                before_csv=args.before,
                after_csv=args.after,
                out_html=out_html,
                real_features_csv=out_dir / "real_features.csv",
                device_profile=args.device_profile,
            )
            print(json.dumps(rep, indent=2))
            if not args.no_browser and rep.get("html_report"):
                _open_path_in_browser_or_explorer(Path(rep["html_report"]))
            return 0

        if args.mode == "compare":
            csvs = list(args.compare_csvs or [])
            if len(csvs) < 2:
                print(
                    "ERROR: --compare-csvs membutuhkan minimal 2 file CSV dari perangkat berbeda.",
                    file=sys.stderr,
                )
                return 2
            missing = [str(p) for p in csvs if not Path(p).is_file()]
            if missing:
                print(f"ERROR: File CSV tidak ditemukan: {', '.join(missing)}", file=sys.stderr)
                return 2
            out_html = args.out or (out_dir / "reports" / "multi_device_comparison.html")
            comp = execute_multi_device_comparison(
                csvs, out_html=out_html, device_profile=args.device_profile
            )
            print(json.dumps(comp, indent=2))
            if not args.no_browser and comp.get("html_report"):
                _open_path_in_browser_or_explorer(Path(comp["html_report"]))
            return 0

        return 1
    except KeyboardInterrupt:
        print("\nDibatalkan oleh pengguna.", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        if getattr(args, "debug", False):
            raise
        msg = str(exc)
        if "LibreHardwareMonitor HTTP API unavailable" in msg:
            print(
                f"ERROR: Server LibreHardwareMonitor belum aktif di {args.lhm_url}.\n"
                "Cara mengaktifkan:\n"
                "  1. Jalankan 'python thermosonar_app.py --mode setup-lhm' atau klik 'Aktifkan LHM Otomatis (Admin)' di GUI.\n"
                "  2. Atau buka LibreHardwareMonitor (Run as Administrator) -> Options -> Remote Web Server -> Run (port 8085).\n"
                "  3. Ulangi perintah ini, atau gunakan --mode csv untuk mengimpor log HWiNFO64/LHM.",
                file=sys.stderr,
            )
            return 1
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1


def _launch_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import matplotlib.pyplot as plt
    import pandas as pd

    from src.device_normalization import normalize_run_and_extract_features
    from src.features import extract_features
    from src.html_report import (
        plot_dual_pulse_and_fit,
        plot_quadrant_and_fisher,
        render_multi_device_html_report,
    )
    from src.lhm_manager import ensure_lhm_extracted_and_configured, launch_bundled_lhm_admin
    from src.models import generate_synthetic_poc_dataset
    from src.probe import (
        DEFAULT_KILL_SWITCH_C,
        DEFAULT_LHM_URL,
        N_SAMPLES,
        fetch_lhm_snapshot,
        load_csv_telemetry,
    )
    from src.real_runner import (
        detect_system_info,
        execute_multi_device_comparison,
        execute_real_world_test,
        execute_repaste_comparison,
        get_diagnostic_engine,
        resolve_workspace_root,
        run_readiness_selfcheck,
    )
    from src.run_experiments import run_real_experiments
    from src.self_benchmark import compare_multi_device_runs

    root_dir = resolve_workspace_root()
    data_dir = root_dir / "data" / "real"
    out_dir = root_dir / "outputs" / "real"
    sys_info = detect_system_info()

    win = tk.Tk()
    win.title("ThermoSonar-RC v2.2 — Thermal Impedance & Root-Cause Diagnostic Studio")
    win.geometry("1040x810")
    win.minsize(900, 680)
    win.configure(bg="#f1f5f9")

    style = ttk.Style(win)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("TNotebook", background="#f1f5f9")
    style.configure("TNotebook.Tab", padding=(12, 6), font=("Segoe UI", 9, "bold"))
    style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"))

    ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
    cancel_event = threading.Event()
    last_html_path: dict[str, Path | None] = {"path": None}
    last_plot_state: dict[str, Any] = {"run": None, "feat": None, "diag": None, "mode": "trace"}

    # =========================================================================
    # TOP DARK HEADER BANNER
    # =========================================================================
    header = tk.Frame(win, bg="#0f172a", padx=16, pady=12)
    header.pack(fill="x")

    hdr_left = tk.Frame(header, bg="#0f172a")
    hdr_left.pack(side="left", fill="x", expand=True)
    tk.Label(
        hdr_left,
        text="ThermoSonar-RC v2.2",
        fg="#38bdf8",
        bg="#0f172a",
        font=("Segoe UI", 16, "bold"),
    ).pack(anchor="w")
    tk.Label(
        hdr_left,
        text=(
            f"Device: {sys_info['laptop_id']}  |  CPU: {sys_info['cpu_model']} "
            f"({sys_info['logical_cores']} threads, base ~{sys_info['clock_base_mhz']:.0f} MHz, "
            f"Profile: {str(sys_info.get('device_profile', 'laptop')).upper()})  |  "
            "by Gilbert Aldrich Rumahorbo (Gar2007)"
        ),
        fg="#cbd5e1",
        bg="#0f172a",
        font=("Segoe UI", 9),
    ).pack(anchor="w", pady=(2, 0))

    hdr_right = tk.Frame(header, bg="#0f172a")
    hdr_right.pack(side="right")

    lhm_status_var = tk.StringVar(value="Sensor LHM: Memeriksa...")
    lhm_lbl = tk.Label(
        hdr_right,
        textvariable=lhm_status_var,
        fg="#fbbf24",
        bg="#1e293b",
        padx=10,
        pady=4,
        font=("Segoe UI", 9, "bold"),
    )
    lhm_lbl.pack(anchor="e", pady=(0, 6))

    lhm_url_var = tk.StringVar(value=DEFAULT_LHM_URL)

    def _check_lhm_now() -> None:
        snap = fetch_lhm_snapshot(url=lhm_url_var.get().strip(), timeout_s=0.8)
        if snap.get("available"):
            pwr = snap.get("power_pkg_w") if snap.get("power_pkg_w") is not None else snap.get("power_w")
            pwr_txt = f"{pwr:.1f} W" if pwr is not None else "Proxy Mode (OK)"
            lhm_status_var.set(f"LHM ONLINE  |  {snap.get('temp_pkg_c'):.1f} °C  |  {pwr_txt}")
            lhm_lbl.configure(fg="#34d399", bg="#064e3b")
        else:
            lhm_status_var.set("LHM OFFLINE  |  Klik 'Aktifkan LHM (Admin)'")
            lhm_lbl.configure(fg="#fbbf24", bg="#451a03")

    def _launch_lhm_auto() -> None:
        lhm_status_var.set("Meluncurkan LibreHardwareMonitor (UAC Admin)...")
        lhm_lbl.configure(fg="#38bdf8", bg="#1e293b")

        def _bg() -> None:
            res = launch_bundled_lhm_admin(root_dir, lhm_url=lhm_url_var.get().strip(), wait_s=7.0)
            ui_queue.put(("lhm_launch_done", res))

        threading.Thread(target=_bg, daemon=True).start()

    def _show_methodology_guide() -> None:
        messagebox.showinfo(
            "Panduan & Metodologi ThermoSonar-RC",
            "1. AKTIVASI SENSOR OTOMATIS (WINDOWS):\n"
            "   Klik 'Aktifkan LHM (Admin)' di kanan atas -> izinkan UAC.\n"
            "   ThermoSonar-RC otomatis mengekstrak LibreHardwareMonitor bawaan & mengaktifkan\n"
            "   Remote Web Server port 8085.\n\n"
            "2. STANDALONE SELF-BENCHMARKING (TANPA DATASET EKSTERNAL):\n"
            "   Setiap uji 90s mengekstrak impedansi Foster 2-RC (R_fast vs R_slow, tau_slow)\n"
            "   lalu menormalisasi ke envelope daya perangkat sendiri s_P = (38 / dP)^0.38 dan\n"
            "   rasio pemulihan 30 detik (eta_cool), sehingga akurat untuk Ultrabook 15W,\n"
            "   Laptop Gaming 65W, hingga PC Desktop 125W secara mandiri.\n\n"
            "3. PERBANDINGAN ANTAR-DEVICE:\n"
            "   Gunakan Tab 4 untuk membandingkan beberapa laptop/PC secara adil berbasis efisiensi\n"
            "   termal ternormalisasi daya (bukan suhu mentah °C).",
        )

    btn_hdr_row = tk.Frame(hdr_right, bg="#0f172a")
    btn_hdr_row.pack(anchor="e")
    ttk.Button(btn_hdr_row, text="Aktifkan LHM (Admin)", command=_launch_lhm_auto, style="Accent.TButton").pack(side="left", padx=3)
    ttk.Button(btn_hdr_row, text="Cek Sensor", command=_check_lhm_now).pack(side="left", padx=3)
    ttk.Button(btn_hdr_row, text="Panduan", command=_show_methodology_guide).pack(side="left", padx=3)

    # =========================================================================
    # VISUAL KPI SUMMARY BAR
    # =========================================================================
    kpi_strip = tk.Frame(win, bg="#f1f5f9", padx=12, pady=8)
    kpi_strip.pack(fill="x")

    kpi_vars = {
        "diag": tk.StringVar(value="Belum ada uji"),
        "self_b": tk.StringVar(value="-"),
        "tim": tk.StringVar(value="-"),
        "air": tk.StringVar(value="-"),
    }
    kpi_cards_meta = [
        ("Diagnosa Utama", "diag", "#0f172a"),
        ("Self-Benchmark Mandiri (Zero-Dataset)", "self_b", "#0369a1"),
        ("TIM Health (Self / Quadrant)", "tim", "#6d28d9"),
        ("Airflow Health (Self / Quadrant)", "air", "#0f766e"),
    ]
    kpi_val_labels: dict[str, tk.Label] = {}
    for col_idx, (title_txt, k_key, accent_col) in enumerate(kpi_cards_meta):
        card = tk.Frame(kpi_strip, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1, padx=10, pady=6)
        card.grid(row=0, column=col_idx, sticky="nsew", padx=4)
        tk.Label(card, text=title_txt, fg="#64748b", bg="#ffffff", font=("Segoe UI", 8, "bold")).pack(anchor="w")
        v_lbl = tk.Label(card, textvariable=kpi_vars[k_key], fg=accent_col, bg="#ffffff", font=("Segoe UI", 11, "bold"))
        v_lbl.pack(anchor="w", pady=(2, 0))
        kpi_val_labels[k_key] = v_lbl
        kpi_strip.columnconfigure(col_idx, weight=1)

    def _update_kpi_from_result(payload: dict[str, Any]) -> None:
        sb = payload.get("self_benchmark", {})
        mq = payload.get("measurement_quality", {})
        grade = mq.get("grade", "VALID")
        eff = payload.get("effective_diagnosis", payload.get("predicted_class", "-"))
        kpi_vars["diag"].set(str(eff)[:34])
        kpi_val_labels["diag"].configure(
            fg="#15803d" if grade == "VALID" else ("#b45309" if grade == "CAUTION" else "#b91c1c")
        )
        if sb:
            kpi_vars["self_b"].set(f"{sb.get('verdict', '-')} ({sb.get('composite_efficiency', 0.0):.1f}%)")
            kpi_vars["tim"].set(f"{sb.get('tim_health_self', 0.0):.1f}% / {payload.get('tim_health_index', 0.0):.1f}%")
            kpi_vars["air"].set(f"{sb.get('airflow_health_self', 0.0):.1f}% / {payload.get('airflow_health_index', 0.0):.1f}%")
        else:
            kpi_vars["self_b"].set("-")
            kpi_vars["tim"].set(f"{payload.get('tim_health_index', 0.0):.1f}%")
            kpi_vars["air"].set(f"{payload.get('airflow_health_index', 0.0):.1f}%")

    notebook = ttk.Notebook(win)
    notebook.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    # =========================================================================
    # TAB 1: Live Real-World Test (90s) + Embedded Interactive Plot Preview
    # =========================================================================
    tab_live = ttk.Frame(notebook, padding=10)
    notebook.add(tab_live, text="1. Uji Live Otomatis (90s)")

    ttk.Label(
        tab_live,
        text="ATURAN KESELAMATAN WAJIB: Letakkan perangkat di MEJA KERAS & RATA (dilarang kain/kasur/bantal/mousepad). Hard Kill-Switch aktif di 95 °C.",
        foreground="#991b1b",
        font=("Segoe UI", 9, "bold"),
        wraplength=960,
    ).pack(fill="x", pady=(0, 6))

    form_f = ttk.LabelFrame(tab_live, text="Identitas & Parameter Uji", padding=8)
    form_f.pack(fill="x")

    lap_var = tk.StringVar(value=sys_info["laptop_id"])
    cpu_var = tk.StringVar(value=sys_info["cpu_model"])
    lbl_var = tk.StringVar(value=_LABEL_CHOICES[0])
    amb_var = tk.StringVar(value="26.0")
    pair_var = tk.StringVar(value="")
    stage_var = tk.StringVar(value="")
    notes_var = tk.StringVar(value="")
    workers_var = tk.StringVar(value="Auto")
    live_prof_var = tk.StringVar(value="auto")
    wait_idle_var = tk.BooleanVar(value=True)
    surf_var = tk.BooleanVar(value=False)

    fields = [
        ("Device ID:", lap_var, 0, 0),
        ("CPU Model:", cpu_var, 0, 2),
        ("Suhu Ruangan (°C):", amb_var, 1, 0),
        ("LHM API URL:", lhm_url_var, 1, 2),
        ("Repaste Pair ID (opsional):", pair_var, 2, 0),
        ("Catatan (opsional):", notes_var, 2, 2),
        ("Worker CPU (Auto/angka):", workers_var, 4, 0),
    ]
    for txt, var, r, c in fields:
        ttk.Label(form_f, text=txt).grid(row=r, column=c, sticky="w", padx=4, pady=2)
        ttk.Entry(form_f, textvariable=var, width=28).grid(row=r, column=c + 1, sticky="ew", padx=4, pady=2)

    ttk.Label(form_f, text="Label Ground Truth:").grid(row=3, column=0, sticky="w", padx=4, pady=2)
    ttk.Combobox(form_f, textvariable=lbl_var, values=_LABEL_CHOICES, state="readonly", width=26).grid(
        row=3, column=1, sticky="ew", padx=4, pady=2
    )
    ttk.Label(form_f, text="Repaste Stage:").grid(row=3, column=2, sticky="w", padx=4, pady=2)
    ttk.Combobox(form_f, textvariable=stage_var, values=["", "before", "after"], state="readonly", width=26).grid(
        row=3, column=3, sticky="ew", padx=4, pady=2
    )
    ttk.Label(form_f, text="Profil Perangkat:").grid(row=5, column=0, sticky="w", padx=4, pady=2)
    ttk.Combobox(form_f, textvariable=live_prof_var, values=list(_PROFILE_CHOICES), state="readonly", width=26).grid(
        row=5, column=1, sticky="ew", padx=4, pady=2
    )
    ttk.Checkbutton(
        form_f,
        text="Tunggu CPU stabil & dingin (< 70 °C) sebelum mulai (maks 30 detik)",
        variable=wait_idle_var,
    ).grid(row=4, column=2, columnspan=2, sticky="w", padx=4, pady=2)

    form_f.columnconfigure(1, weight=1)
    form_f.columnconfigure(3, weight=1)

    ttk.Checkbutton(
        tab_live,
        text="Saya mengonfirmasi perangkat berada di permukaan keras & rata dan siap dipantau selama 90 detik (Kill-Switch 95 °C).",
        variable=surf_var,
    ).pack(anchor="w", pady=5)

    ctrl_f = ttk.Frame(tab_live)
    ctrl_f.pack(fill="x", pady=(0, 6))
    btn_start = ttk.Button(ctrl_f, text="MULAI UJI 90 DETIK OTOMATIS", style="Accent.TButton")
    btn_start.pack(side="left", padx=(0, 6))
    btn_stop = ttk.Button(ctrl_f, text="STOP DARURAT", state="disabled")
    btn_stop.pack(side="left", padx=(0, 6))
    btn_toggle_plot = ttk.Button(ctrl_f, text="Ganti Grafik (2-RC / Kuadran)", state="disabled")
    btn_toggle_plot.pack(side="left", padx=(0, 6))
    btn_open_html = ttk.Button(ctrl_f, text="Buka Laporan HTML Lengkap", state="disabled")
    btn_open_html.pack(side="right")

    prog_var = tk.DoubleVar(value=0.0)
    ttk.Progressbar(tab_live, variable=prog_var, maximum=N_SAMPLES).pack(fill="x", pady=(0, 3))
    live_readout_var = tk.StringVar(value="Siap memulai uji Dual-Pulse 90 detik.")
    ttk.Label(tab_live, textvariable=live_readout_var, font=("Consolas", 9, "bold")).pack(anchor="w", pady=(0, 4))

    # Split pane: Interactive Matplotlib Preview + Console Log
    live_pane = ttk.PanedWindow(tab_live, orient="horizontal")
    live_pane.pack(fill="both", expand=True)

    plot_holder = ttk.LabelFrame(live_pane, text="Pratinjau Grafik Diagnostik Interaktif", padding=4)
    log_holder = ttk.LabelFrame(live_pane, text="Log & Ringkasan JSON", padding=4)
    live_pane.add(plot_holder, weight=3)
    live_pane.add(log_holder, weight=2)

    plot_canvas_ref: dict[str, Any] = {"canvas": None, "fig": None}
    plot_placeholder = ttk.Label(
        plot_holder,
        text="Grafik Foster 2-RC & Kuadran 2-Sumbu akan tampil di sini setelah uji Live / analisis CSV selesai.",
        justify="center",
        wraplength=360,
    )
    plot_placeholder.pack(expand=True)

    live_log = scrolledtext.ScrolledText(log_holder, height=12, font=("Consolas", 8))
    live_log.pack(fill="both", expand=True)

    def _append_log(widget: scrolledtext.ScrolledText, msg: str) -> None:
        widget.insert("end", msg + "\n")
        widget.see("end")

    def _render_embedded_plot() -> None:
        if last_plot_state["run"] is None or last_plot_state["feat"] is None or last_plot_state["diag"] is None:
            return
        if plot_placeholder.winfo_exists():
            plot_placeholder.pack_forget()
        if plot_canvas_ref["canvas"] is not None:
            plot_canvas_ref["canvas"].get_tk_widget().destroy()
        if plot_canvas_ref["fig"] is not None:
            plt.close(plot_canvas_ref["fig"])

        if last_plot_state["mode"] == "trace":
            fig = plot_dual_pulse_and_fit(last_plot_state["run"], last_plot_state["feat"])
        else:
            fig = plot_quadrant_and_fisher(last_plot_state["diag"])
        fig.set_size_inches(6.2, 3.0)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=plot_holder)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        plot_canvas_ref["canvas"] = canvas
        plot_canvas_ref["fig"] = fig

    def _toggle_plot_mode() -> None:
        last_plot_state["mode"] = "quadrant" if last_plot_state["mode"] == "trace" else "trace"
        _render_embedded_plot()

    def _open_last_html() -> None:
        if last_html_path["path"] is not None:
            _open_path_in_browser_or_explorer(last_html_path["path"])

    btn_toggle_plot.configure(command=_toggle_plot_mode)
    btn_open_html.configure(command=_open_last_html)

    def _load_plot_from_csv_path(saved_csv_path: str, device_profile: str = "auto", cpu_name: str | None = None) -> None:
        try:
            meta_hint = {"cpu_model": cpu_name} if cpu_name else None
            r_obj = load_csv_telemetry(Path(saved_csv_path), metadata=meta_hint)
            nr_obj, f_obj, norm_sum = normalize_run_and_extract_features(
                r_obj, device_profile=device_profile
            )
            eng_obj, _ = get_diagnostic_engine(
                out_dir / "real_features.csv", device_profile=norm_sum.resolved_profile
            )
            d_obj = eng_obj.diagnose(f_obj.vector)
            last_plot_state.update({"run": nr_obj, "feat": f_obj, "diag": d_obj})
            btn_toggle_plot.configure(state="normal")
            _render_embedded_plot()
        except Exception:
            pass

    def _start_live_probe() -> None:
        if not surf_var.get():
            messagebox.showwarning("Konfirmasi Keselamatan", "Centang konfirmasi permukaan keras & rata terlebih dahulu.")
            return
        try:
            amb_val = float(amb_var.get()) if amb_var.get().strip() else 26.0
        except ValueError:
            messagebox.showerror("Input Tidak Valid", "Suhu ruangan harus berupa angka (misal 26.0).")
            return

        w_raw = workers_var.get().strip().lower()
        n_workers_arg: int | None = None
        if w_raw and w_raw != "auto":
            try:
                n_workers_arg = max(1, int(w_raw))
            except ValueError:
                messagebox.showerror("Input Tidak Valid", "Worker CPU harus 'Auto' atau bilangan bulat >= 1.")
                return

        cancel_event.clear()
        btn_start.configure(state="disabled")
        btn_stop.configure(state="normal")
        prog_var.set(0)
        live_log.delete("1.0", "end")
        _append_log(live_log, "Memulai protokol Dual-Pulse 90s + Self-Benchmark Mandiri + Foster 2-RC...")

        def _worker() -> None:
            try:
                lbl_val = "" if lbl_var.get() == _LABEL_CHOICES[0] else lbl_var.get()

                def _cb(k: int, phase: str, t_pkg: float, pwr: float | None, clk: float) -> None:
                    ui_queue.put(("progress", (k, phase, t_pkg, pwr, clk)))

                res = execute_real_world_test(
                    source="live",
                    laptop_id=lap_var.get(),
                    cpu_model=cpu_var.get(),
                    label=lbl_val,
                    ambient_temp_c=amb_val,
                    clock_base_mhz=sys_info["clock_base_mhz"],
                    surface_confirmed=True,
                    kill_switch_c=DEFAULT_KILL_SWITCH_C,
                    lhm_url=lhm_url_var.get().strip(),
                    repaste_pair_id=pair_var.get().strip(),
                    repaste_stage=stage_var.get().strip(),
                    notes=notes_var.get().strip(),
                    data_dir=data_dir,
                    out_dir=out_dir,
                    n_workers=n_workers_arg,
                    wait_for_idle_s=30.0 if wait_idle_var.get() else 0.0,
                    device_profile=live_prof_var.get().strip() or "auto",
                    progress_cb=_cb,
                    cancel_event=cancel_event,
                )
                ui_queue.put(("live_done", res))
            except Exception as exc:
                ui_queue.put(("live_error", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_live_probe() -> None:
        cancel_event.set()
        live_readout_var.set("Menghentikan worker CPU dengan aman...")

    btn_start.configure(command=_start_live_probe)
    btn_stop.configure(command=_stop_live_probe)

    # =========================================================================
    # TAB 2: Uji dari File CSV (HWiNFO64 / LHM)
    # =========================================================================
    tab_csv = ttk.Frame(notebook, padding=12)
    notebook.add(tab_csv, text="2. Analisis Log CSV (HWiNFO/LHM)")

    csv_path_var = tk.StringVar(value="")
    csv_lbl_var = tk.StringVar(value=_LABEL_CHOICES[0])
    csv_lap_var = tk.StringVar(value=sys_info["laptop_id"])
    csv_clk_var = tk.StringVar(value=str(sys_info["clock_base_mhz"]))
    csv_prof_var = tk.StringVar(value="auto")

    csv_box = ttk.LabelFrame(tab_csv, text="Pilih Log Telemetri 90 Detik (.csv)", padding=10)
    csv_box.pack(fill="x")
    ttk.Entry(csv_box, textvariable=csv_path_var, width=62).grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=4)

    def _browse_csv() -> None:
        p = filedialog.askopenfilename(title="Pilih File CSV HWiNFO64 / LHM", filetypes=[("CSV files", "*.csv"), ("All", "*.*")])
        if p:
            csv_path_var.set(p)

    ttk.Button(csv_box, text="Pilih File CSV...", command=_browse_csv).grid(row=0, column=2, padx=6, pady=4)
    ttk.Label(csv_box, text="Device ID:").grid(row=1, column=0, sticky="w", padx=4, pady=3)
    ttk.Entry(csv_box, textvariable=csv_lap_var, width=25).grid(row=1, column=1, sticky="w", padx=4, pady=3)
    ttk.Label(csv_box, text="Label (opsional):").grid(row=2, column=0, sticky="w", padx=4, pady=3)
    ttk.Combobox(csv_box, textvariable=csv_lbl_var, values=_LABEL_CHOICES, state="readonly", width=23).grid(
        row=2, column=1, sticky="w", padx=4, pady=3
    )
    ttk.Label(csv_box, text="Base Clock [MHz] (jika tanpa Watt):").grid(row=3, column=0, sticky="w", padx=4, pady=3)
    ttk.Entry(csv_box, textvariable=csv_clk_var, width=25).grid(row=3, column=1, sticky="w", padx=4, pady=3)
    ttk.Label(csv_box, text="Profil Perangkat:").grid(row=4, column=0, sticky="w", padx=4, pady=3)
    ttk.Combobox(csv_box, textvariable=csv_prof_var, values=list(_PROFILE_CHOICES), state="readonly", width=23).grid(
        row=4, column=1, sticky="w", padx=4, pady=3
    )
    csv_box.columnconfigure(1, weight=1)

    csv_log = scrolledtext.ScrolledText(tab_csv, height=16, font=("Consolas", 9))

    def _run_csv_test() -> None:
        raw_p = csv_path_var.get().strip()
        if not raw_p or not Path(raw_p).is_file():
            messagebox.showwarning("File CSV", "Pilih file CSV yang valid terlebih dahulu.")
            return
        try:
            clk_v = float(csv_clk_var.get()) if csv_clk_var.get().strip() else sys_info["clock_base_mhz"]
            lbl_v = "" if csv_lbl_var.get() == _LABEL_CHOICES[0] else csv_lbl_var.get()
            res = execute_real_world_test(
                source="csv",
                csv_path=Path(raw_p),
                laptop_id=csv_lap_var.get(),
                label=lbl_v,
                clock_base_mhz=clk_v,
                surface_confirmed=True,
                data_dir=data_dir,
                out_dir=out_dir,
                device_profile=csv_prof_var.get().strip() or "auto",
            )
            last_html_path["path"] = Path(res["html_report"])
            btn_open_html.configure(state="normal")
            _update_kpi_from_result(res)
            _load_plot_from_csv_path(
                res["saved_csv"],
                device_profile=res.get("device_profile", "auto"),
                cpu_name=res.get("cpu_model"),
            )
            csv_log.delete("1.0", "end")
            _append_log(csv_log, json.dumps({k: v for k, v in res.items() if k != "real_summary"}, indent=2))
            _open_path_in_browser_or_explorer(Path(res["html_report"]))
        except Exception as exc:
            messagebox.showerror("Gagal Memproses CSV", str(exc))

    ttk.Button(tab_csv, text="Import, Hitung 2-RC & Buka Laporan HTML", command=_run_csv_test, style="Accent.TButton").pack(anchor="w", pady=8)
    csv_log.pack(fill="both", expand=True)

    # =========================================================================
    # TAB 3: Repaste & Evaluasi Dataset Riil
    # =========================================================================
    tab_eval = ttk.Frame(notebook, padding=12)
    notebook.add(tab_eval, text="3. Validasi Repaste & Dataset")

    rep_box = ttk.LabelFrame(tab_eval, text="Validasi Pasangan Before–After Repaste (Perangkat yang Sama)", padding=10)
    rep_box.pack(fill="x", pady=(0, 8))
    b_var = tk.StringVar(value="")
    a_var = tk.StringVar(value="")
    ttk.Label(rep_box, text="Before CSV:").grid(row=0, column=0, sticky="w")
    ttk.Entry(rep_box, textvariable=b_var, width=54).grid(row=0, column=1, sticky="ew", padx=4)
    ttk.Button(rep_box, text="Browse...", command=lambda: b_var.set(filedialog.askopenfilename(filetypes=[("CSV", "*.csv")]) or b_var.get())).grid(row=0, column=2)
    ttk.Label(rep_box, text="After CSV:").grid(row=1, column=0, sticky="w", pady=4)
    ttk.Entry(rep_box, textvariable=a_var, width=54).grid(row=1, column=1, sticky="ew", padx=4, pady=4)
    ttk.Button(rep_box, text="Browse...", command=lambda: a_var.set(filedialog.askopenfilename(filetypes=[("CSV", "*.csv")]) or a_var.get())).grid(row=1, column=2, pady=4)
    rep_box.columnconfigure(1, weight=1)

    eval_log = scrolledtext.ScrolledText(tab_eval, height=16, font=("Consolas", 9))

    def _run_repaste_gui() -> None:
        if not Path(b_var.get().strip()).is_file() or not Path(a_var.get().strip()).is_file():
            messagebox.showwarning("Input Repaste", "Pilih kedua file CSV Before dan After terlebih dahulu.")
            return
        try:
            out_h = out_dir / "reports" / "repaste_comparison.html"
            rep = execute_repaste_comparison(Path(b_var.get()), Path(a_var.get()), out_html=out_h, real_features_csv=out_dir / "real_features.csv")
            eval_log.delete("1.0", "end")
            _append_log(eval_log, json.dumps(rep, indent=2))
            _open_path_in_browser_or_explorer(out_h)
        except Exception as exc:
            messagebox.showerror("Error Repaste", str(exc))

    def _eval_all_real() -> None:
        meta_p = data_dir / "metadata.csv"
        if not meta_p.is_file():
            messagebox.showinfo("Data Riil Belum Ada", f"Belum ada file {meta_p}. Jalankan minimal 1 uji pada Tab 1 atau Tab 2.")
            return
        try:
            summary = run_real_experiments(meta_p, output_dir=out_dir)
            eval_log.delete("1.0", "end")
            _append_log(eval_log, json.dumps(summary, indent=2))
            messagebox.showinfo("Evaluasi Selesai", f"Berhasil mengevaluasi {summary.get('n_runs', 0)} run riil ke {out_dir}")
        except Exception as exc:
            messagebox.showerror("Error Evaluasi", str(exc))

    def _refresh_meta_preview() -> None:
        meta_p = data_dir / "metadata.csv"
        eval_log.delete("1.0", "end")
        if meta_p.is_file():
            df_m = pd.read_csv(meta_p)
            _append_log(eval_log, f"Total rekaman riil di {meta_p}: {len(df_m)} baris\n")
            _append_log(eval_log, df_m.to_string(index=False))
        else:
            _append_log(eval_log, f"Belum ada {meta_p}. Jalankan uji Live / CSV terlebih dahulu.")

    btn_row = ttk.Frame(tab_eval)
    btn_row.pack(fill="x", pady=(0, 8))
    ttk.Button(btn_row, text="Bandingkan Before vs After Repaste", command=_run_repaste_gui, style="Accent.TButton").pack(side="left", padx=(0, 8))
    ttk.Button(btn_row, text="Evaluasi Ulang Semua Data Riil", command=_eval_all_real).pack(side="left", padx=(0, 8))
    ttk.Button(btn_row, text="Lihat Daftar Rekaman Riil", command=_refresh_meta_preview).pack(side="left")
    eval_log.pack(fill="both", expand=True)

    # =========================================================================
    # TAB 4: Bandingkan Antar-Device (Cross-Device TDP-Normalized Benchmark)
    # =========================================================================
    tab_cmp = ttk.Frame(notebook, padding=12)
    notebook.add(tab_cmp, text="4. Bandingkan Antar-Device")

    ttk.Label(
        tab_cmp,
        text=(
            "Bandingkan efisiensi termal laptop/PC berbeda (Ultrabook 15W vs Laptop Gaming 65W vs Desktop 125W) "
            "secara adil menggunakan skor Foster 2-RC ternormalisasi daya dan pemulihan 30 detik."
        ),
        wraplength=960,
        font=("Segoe UI", 9),
    ).pack(anchor="w", pady=(0, 6))

    cmp_files: list[Path] = []
    cmp_include_refs = tk.BooleanVar(value=True)

    cmp_top = ttk.Frame(tab_cmp)
    cmp_top.pack(fill="x", pady=(0, 6))
    cmp_listbox = tk.Listbox(tab_cmp, height=4, font=("Consolas", 9))

    def _refresh_cmp_list() -> None:
        cmp_listbox.delete(0, "end")
        for p in cmp_files:
            cmp_listbox.insert("end", str(p))

    def _add_cmp_csvs() -> None:
        chosen = filedialog.askopenfilenames(title="Pilih File CSV Perangkat", filetypes=[("CSV files", "*.csv"), ("All", "*.*")])
        for p_str in chosen:
            p = Path(p_str)
            if p not in cmp_files:
                cmp_files.append(p)
        _refresh_cmp_list()

    def _load_local_runs_for_cmp() -> None:
        runs_folder = data_dir / "runs"
        if runs_folder.is_dir():
            for p in sorted(runs_folder.glob("*.csv")):
                if p not in cmp_files:
                    cmp_files.append(p)
        _refresh_cmp_list()

    def _clear_cmp_list() -> None:
        cmp_files.clear()
        _refresh_cmp_list()

    ttk.Button(cmp_top, text="Tambah CSV Device...", command=_add_cmp_csvs).pack(side="left", padx=(0, 6))
    ttk.Button(cmp_top, text="Muat Rekaman Lokal", command=_load_local_runs_for_cmp).pack(side="left", padx=(0, 6))
    ttk.Button(cmp_top, text="Kosongkan Daftar", command=_clear_cmp_list).pack(side="left", padx=(0, 12))
    ttk.Checkbutton(
        cmp_top,
        text="Sertakan 3 Profil Referensi Sehat (Ultrabook 15W / Gaming 45W / Workstation 85W)",
        variable=cmp_include_refs,
    ).pack(side="left")

    cmp_listbox.pack(fill="x", pady=(0, 8))

    cols = ("rank", "device", "regime", "dp", "tpeak", "rf_rs", "cool", "tim", "air", "comp", "verdict")
    cmp_tree = ttk.Treeview(tab_cmp, columns=cols, show="headings", height=10)
    col_specs = [
        ("rank", "Rank", 48),
        ("device", "Device", 180),
        ("regime", "Power Regime", 130),
        ("dp", "dP [W]", 62),
        ("tpeak", "T_peak", 62),
        ("rf_rs", "R_fast / R_slow", 105),
        ("cool", "Cool 30s", 70),
        ("tim", "TIM Self", 70),
        ("air", "Air Self", 70),
        ("comp", "Skor", 62),
        ("verdict", "Verdict", 120),
    ]
    for cid, ctitle, cwidth in col_specs:
        cmp_tree.heading(cid, text=ctitle)
        cmp_tree.column(cid, width=cwidth, anchor="center" if cid not in {"device", "regime"} else "w")

    def _run_multi_device_gui() -> None:
        records = []
        try:
            for p in cmp_files:
                r = load_csv_telemetry(p, metadata={"laptop_id": p.stem, "data_origin": "REAL_FIELD_MEASURED"})
                nr, nf, _ = normalize_run_and_extract_features(r, device_profile="auto")
                records.append((p.stem, nr, nf))
            if cmp_include_refs.get():
                poc_runs, _, poc_y, poc_laps = generate_synthetic_poc_dataset(n_per_class_per_laptop=1, seed=42)
                seen_laps: set[str] = set()
                for r_p, y_p, l_p in zip(poc_runs, poc_y, poc_laps):
                    if y_p == "Optimal" and str(l_p) not in seen_laps:
                        seen_laps.add(str(l_p))
                        records.append((f"[Ref] {l_p}", r_p, extract_features(r_p)))
            if len(records) < 2:
                messagebox.showwarning("Perbandingan Antar-Device", "Tambahkan minimal 2 perangkat (atau centang profil referensi).")
                return
            comp = compare_multi_device_runs(records)
            out_h = out_dir / "reports" / "multi_device_comparison.html"
            out_h.parent.mkdir(parents=True, exist_ok=True)
            out_h.write_text(render_multi_device_html_report(comp), encoding="utf-8")

            for item in cmp_tree.get_children():
                cmp_tree.delete(item)
            for d in comp["devices"]:
                cmp_tree.insert(
                    "",
                    "end",
                    values=(
                        f"#{d['rank']}",
                        d["device_id"],
                        d["power_regime"],
                        f"{d['sustained_delta_power_w']:.1f}",
                        f"{d['t_peak_c']:.1f}°C",
                        f"{d['R_fast']:.3f}/{d['R_slow']:.3f}",
                        f"{d['cooldown_efficiency_eta'] * 100.0:.1f}%",
                        f"{d['tim_health_self']:.1f}%",
                        f"{d['airflow_health_self']:.1f}%",
                        f"{d['composite_efficiency']:.1f}%",
                        d["verdict"],
                    ),
                )
            _open_path_in_browser_or_explorer(out_h)
        except Exception as exc:
            messagebox.showerror("Gagal Membandingkan Perangkat", str(exc))

    ttk.Button(
        tab_cmp,
        text="Jalankan Perbandingan Antar-Device & Buka Laporan HTML",
        command=_run_multi_device_gui,
        style="Accent.TButton",
    ).pack(anchor="w", pady=(0, 8))
    cmp_tree.pack(fill="both", expand=True)

    # =========================================================================
    # TAB 5: Self-Check & Pengaturan Sistem
    # =========================================================================
    tab_tools = ttk.Frame(notebook, padding=12)
    notebook.add(tab_tools, text="5. Self-Check & Pengaturan")

    tools_log = scrolledtext.ScrolledText(tab_tools, height=20, font=("Consolas", 9))

    def _run_selfcheck_gui() -> None:
        res = run_readiness_selfcheck(lhm_url=lhm_url_var.get().strip(), verify_workers=True)
        tools_log.delete("1.0", "end")
        _append_log(tools_log, json.dumps(res, indent=2))
        _check_lhm_now()

    def _setup_lhm_gui() -> None:
        info = ensure_lhm_extracted_and_configured(root_dir)
        tools_log.delete("1.0", "end")
        _append_log(tools_log, json.dumps(info, indent=2))
        if info.get("exe_ready"):
            messagebox.showinfo(
                "LibreHardwareMonitor Siap",
                f"LHM bawaan siap di:\n{info['exe_path']}\n\nPort 8085 sudah dikonfigurasi otomatis. "
                "Klik 'Aktifkan LHM (Admin)' di kanan atas untuk menyalakannya.",
            )
        else:
            messagebox.showwarning("LHM Bawaan Tidak Ditemukan", "Arsip vendor/LibreHardwareMonitor tidak ditemukan.")

    def _launch_streamlit() -> None:
        app_py = root_dir / "app.py"
        if not app_py.is_file():
            messagebox.showinfo("Streamlit Tidak Tersedia", "app.py hanya tersedia di folder sumber repositori penuh.")
            return
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(app_py)], cwd=str(root_dir))

    t_btns = ttk.Frame(tab_tools)
    t_btns.pack(fill="x", pady=(0, 8))
    ttk.Button(t_btns, text="Jalankan Self-Check (+Stress Worker)", command=_run_selfcheck_gui, style="Accent.TButton").pack(side="left", padx=(0, 6))
    ttk.Button(t_btns, text="Ekstrak & Setup LHM Bawaan", command=_setup_lhm_gui).pack(side="left", padx=(0, 6))
    ttk.Button(t_btns, text="Buka Folder outputs/real", command=lambda: _open_path_in_browser_or_explorer(out_dir)).pack(side="left", padx=(0, 6))
    ttk.Button(t_btns, text="Buka Web Dashboard (Streamlit)", command=_launch_streamlit).pack(side="left")
    tools_log.pack(fill="both", expand=True)

    # Background queue polling loop (thread-safe Tkinter updates)
    def _poll_queue() -> None:
        try:
            while True:
                kind, payload = ui_queue.get_nowait()
                if kind == "lhm_launch_done":
                    _check_lhm_now()
                    if payload.get("online"):
                        messagebox.showinfo("LHM Online", payload.get("message", "LHM aktif!"))
                    else:
                        messagebox.showwarning("Status LHM", payload.get("message", "LHM belum merespons."))
                elif kind == "progress":
                    k, phase, t_pkg, pwr, clk = payload
                    pwr_txt = f"{pwr:.1f} W" if pwr is not None else "proxy"
                    if k < 0:
                        live_readout_var.set(
                            f"[Pre-Flight] Menunggu CPU stabil (<70 °C): {t_pkg:.1f} °C | {pwr_txt} | {clk:.0f} MHz"
                        )
                    else:
                        prog_var.set(k + 1)
                        live_readout_var.set(
                            f"[{k + 1}/{N_SAMPLES}] Fase: {phase} | Suhu: {t_pkg:.1f} °C | Daya: {pwr_txt} | Clock: {clk:.0f} MHz"
                        )
                elif kind == "live_done":
                    btn_start.configure(state="normal")
                    btn_stop.configure(state="disabled")
                    prog_var.set(N_SAMPLES)
                    last_html_path["path"] = Path(payload["html_report"])
                    btn_open_html.configure(state="normal")
                    _update_kpi_from_result(payload)
                    _load_plot_from_csv_path(
                        payload["saved_csv"],
                        device_profile=payload.get("device_profile", "auto"),
                        cpu_name=payload.get("cpu_model"),
                    )
                    mq = payload.get("measurement_quality", {})
                    eff = payload.get("effective_diagnosis", payload["predicted_class"])
                    live_readout_var.set(
                        f"SELESAI ({mq.get('grade', 'VALID')}): {eff} | "
                        f"TIM={payload['tim_health_index']:.1f}% | Airflow={payload['airflow_health_index']:.1f}%"
                    )
                    summary_view = {k: v for k, v in payload.items() if k != "real_summary"}
                    _append_log(live_log, "\n=== HASIL DIAGNOSIS ===")
                    _append_log(live_log, json.dumps(summary_view, indent=2))
                    if mq.get("grade") == "INVALID_RETEST_REQUIRED":
                        messagebox.showwarning(
                            f"Kualitas Pengukuran: {mq.get('grade')}",
                            "\n".join(mq.get("reasons", [])) + "\n\nSaran: " + mq.get("recommended_next_step", ""),
                        )
                    _open_path_in_browser_or_explorer(Path(payload["html_report"]))
                elif kind == "live_error":
                    btn_start.configure(state="normal")
                    btn_stop.configure(state="disabled")
                    live_readout_var.set("Gagal menjalankan uji live.")
                    _append_log(live_log, f"\nERROR: {payload}")
                    messagebox.showerror("Uji Live Gagal", str(payload))
        except queue.Empty:
            pass
        win.after(120, _poll_queue)

    win.after(150, _check_lhm_now)
    win.after(120, _poll_queue)
    win.mainloop()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ThermoSonar-RC Desktop & Automated Thermal Diagnostic Suite"
    )
    parser.add_argument(
        "--mode",
        choices=["gui", "selfcheck", "setup-lhm", "live", "csv", "eval", "repaste", "compare"],
        default="gui",
        help="Execution mode (default: gui).",
    )
    parser.add_argument("--surface-confirmed", action="store_true", help="Confirm hard flat surface for --mode live.")
    parser.add_argument("--laptop-id", type=str, default=None, help="Device identifier.")
    parser.add_argument("--cpu-model", type=str, default=None, help="CPU model label.")
    parser.add_argument("--label", type=str, default="", help="Optional ground-truth class label.")
    parser.add_argument("--ambient", type=float, default=26.0, help="Ambient room temperature in deg C.")
    parser.add_argument("--clock-base", type=float, default=None, help="Nominal CPU base clock in MHz.")
    parser.add_argument("--kill-switch", type=float, default=_DEFAULT_KILL_SWITCH_C, help="Thermal kill-switch threshold in deg C.")
    parser.add_argument("--lhm-url", type=str, default=_DEFAULT_LHM_URL, help="LibreHardwareMonitor HTTP API URL.")
    parser.add_argument("--workers", type=int, default=None, help="Override CPU burn worker count (default: auto).")
    parser.add_argument("--wait-idle", type=float, default=0.0, help="Wait up to N seconds for CPU < 70 C & stable before starting live probe.")
    parser.add_argument(
        "--device-profile",
        choices=list(_PROFILE_CHOICES),
        default="auto",
        help="Hardware & sensor normalization profile (auto|desktop|laptop|raw).",
    )
    parser.add_argument("--verify-workers", action="store_true", help="Also stress-test burn worker pool during --mode selfcheck.")
    parser.add_argument("--repaste-pair-id", type=str, default="", help="Optional repaste pair identifier.")
    parser.add_argument("--repaste-stage", type=str, default="", help="Optional repaste stage (before/after).")
    parser.add_argument("--notes", type=str, default="", help="Optional test notes.")
    parser.add_argument("--csv", type=Path, default=None, help="Input CSV path for --mode csv.")
    parser.add_argument("--compare-csvs", type=Path, nargs="+", default=None, help="2+ CSV files for --mode compare.")
    parser.add_argument("--real-metadata", type=Path, default=None, help="Metadata CSV path for --mode eval.")
    parser.add_argument("--before", type=Path, default=None, help="Before-repaste CSV for --mode repaste.")
    parser.add_argument("--after", type=Path, default=None, help="After-repaste CSV for --mode repaste.")
    parser.add_argument("--out", type=Path, default=None, help="Output HTML path for --mode repaste or --mode compare.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data/real directory.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override outputs/real directory.")
    parser.add_argument("--mock", action="store_true", help="Use mock sensor mode for offline testing.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open HTML report in browser.")
    parser.add_argument("--debug", action="store_true", help="Show full Python traceback on CLI errors.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.mode == "gui":
        return _launch_gui()
    return _run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
