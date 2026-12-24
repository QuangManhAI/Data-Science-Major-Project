"""Unified simulation launcher for Robo-helper-in-Hospital.

Launches all backend Python servers (YOLO, STT/NLU, optional TTS) and Godot
in a single command, waits for WebSocket servers to be ready, and cleanly shuts down
all child processes when Godot exits or Ctrl+C is pressed.
"""

from __future__ import annotations

import argparse
import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

REPO_ROOT = Path(__file__).resolve().parent
PYTHON_DIR = REPO_ROOT / "sim_vision" / "python"
GODOT_DIR = REPO_ROOT / "sim_vision" / "godot"

CHILD_PROCESSES: List[subprocess.Popen] = []
OPEN_LOG_FILES: List[Any] = []


def log(msg: str) -> None:
    """Print immediately with flush."""
    print(msg, flush=True)


def get_log_handle(
    name: str, enable_file_logging: bool, log_dir: Path
) -> tuple[Optional[Any], Optional[Path]]:
    """Open a line-buffered file handle for process stdout/stderr redirection."""
    if not enable_file_logging:
        return None, None
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    f = open(log_path, "w", encoding="utf-8", buffering=1)
    OPEN_LOG_FILES.append(f)
    return f, log_path


def cleanup() -> None:
    """Terminate all spawned server subprocesses and close file handles."""
    if not CHILD_PROCESSES and not OPEN_LOG_FILES:
        return
    log("\n[Launcher] Shutting down background servers...")
    for p in CHILD_PROCESSES:
        if p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
    time.sleep(0.5)
    for p in CHILD_PROCESSES:
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
    CHILD_PROCESSES.clear()

    for f in OPEN_LOG_FILES:
        try:
            f.flush()
            f.close()
        except Exception:
            pass
    OPEN_LOG_FILES.clear()
    log("[Launcher] All servers stopped and log files closed.")


def handle_signal(sig, frame) -> None:
    cleanup()
    sys.exit(0)


def find_python() -> Path:
    """Find the preferred Python executable with project dependencies."""
    candidates = [
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv" / "bin" / "python",
        PYTHON_DIR / ".venv" / "Scripts" / "python.exe",
        PYTHON_DIR / ".venv" / "bin" / "python",
        Path(sys.executable),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return Path(sys.executable)


def find_tts_python(default: Path) -> Path:
    """TTS cần venv riêng .venv-tts (gói vieneu); không có thì dùng Python chính."""
    for c in [
        PYTHON_DIR / ".venv-tts" / "Scripts" / "python.exe",
        PYTHON_DIR / ".venv-tts" / "bin" / "python",
        REPO_ROOT / ".venv-tts" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv-tts" / "bin" / "python",
    ]:
        if c.is_file():
            return c
    return default


def _pick_godot_in_dir(directory: Path) -> Optional[Path]:
    """Pick a Godot executable inside a directory, preferring *_console.exe on Windows."""
    if not directory.is_dir():
        return None
    exes = [p for p in directory.glob("Godot*.exe") if p.is_file()]
    if not exes:
        return None
    for c in sorted(exes, key=lambda x: "console" not in x.name.lower()):
        return c
    return None


def _resolve_godot_candidate(raw: str) -> Optional[Path]:
    cleaned = raw.strip().strip('"').strip("'")
    if not cleaned:
        return None
    p = Path(cleaned)
    if p.is_file():
        return p
    if p.is_dir():
        return _pick_godot_in_dir(p)
    return None


def find_godot(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Find the Godot binary across Windows, macOS, and Linux."""
    if explicit_path:
        found = _resolve_godot_candidate(explicit_path)
        if found:
            return found

    for env_name in ("GODOT_BIN", "GODOT"):
        env_path = os.environ.get(env_name)
        if env_path:
            found = _resolve_godot_candidate(env_path)
            if found:
                return found

    import shutil

    # 1. System PATH lookup (works on Linux, macOS with brew, Windows)
    for name in ["godot", "godot4", "godot-bin", "godot.exe", "godot4.exe"]:
        found_str = shutil.which(name)
        if found_str:
            return Path(found_str)

    # 2. macOS common application bundles and paths
    if sys.platform == "darwin":
        mac_candidates = [
            Path("/Applications/Godot.app/Contents/MacOS/Godot"),
            Path("/Applications/Godot_4.app/Contents/MacOS/Godot"),
            Path.home() / "Applications" / "Godot.app" / "Contents" / "MacOS" / "Godot",
            Path("/opt/homebrew/bin/godot"),
            Path("/usr/local/bin/godot"),
        ]
        for c in mac_candidates:
            if c.is_file():
                return c

    # 3. Windows common install folders (Program Files, LocalAppData, Downloads)
    if sys.platform == "win32":
        win_roots = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
        ]
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            win_roots.append(Path(local_app) / "Programs")
        for root in win_roots:
            if not root.is_dir():
                continue
            direct = _pick_godot_in_dir(root)
            if direct:
                return direct
            nested = [p for p in root.glob("Godot*/Godot*.exe") if p.is_file()]
            if nested:
                return sorted(nested, key=lambda x: "console" not in x.name.lower())[0]
        known_default = Path(r"C:\Program Files\Godot_v4.7.2-stable_win64.exe\Godot_v4.7.2-stable_win64.exe")
        if known_default.is_file():
            return known_default

        downloads_dir = Path.home() / "Downloads"
        download_candidates = [p for p in downloads_dir.glob("**/Godot*.exe") if p.is_file()]
        if download_candidates:
            return sorted(download_candidates, key=lambda x: "console" not in x.name.lower())[0]

    # 4. Linux common user paths & Flatpak
    if sys.platform.startswith("linux"):
        linux_candidates = [
            Path.home() / ".local" / "bin" / "godot",
            Path.home() / ".local" / "bin" / "godot4",
            Path.home() / "bin" / "godot",
            Path("/usr/bin/godot"),
            Path("/usr/local/bin/godot"),
            Path("/var/lib/flatpak/exports/bin/org.godotengine.Godot"),
            Path.home() / ".local" / "share" / "flatpak" / "exports" / "bin" / "org.godotengine.Godot",
        ]
        for c in linux_candidates:
            if c.is_file():
                return c

    return None


def wait_for_ws(
    port: int,
    host: str = "127.0.0.1",
    timeout: float = 180.0,
    desc: str = "",
    proc: Optional[subprocess.Popen] = None,
    log_path: Optional[Path] = None,
) -> bool:
    """Wait until WebSocket server is ready and responds to handshake."""
    start = time.time()
    url = f"ws://{host}:{port}"
    log(f"[Launcher] Waiting for {desc} on {url} (timeout={int(timeout)}s)...")
    while time.time() - start < timeout:
        if proc is not None and proc.poll() is not None:
            log(f"[Launcher] -> {desc} exited unexpectedly with code {proc.returncode}!")
            if log_path:
                log(f"[Launcher] -> See details in log file: {log_path}")
            return False
        try:
            from websockets.sync.client import connect
            with connect(url, open_timeout=1.0, close_timeout=1.0) as ws:
                elapsed = time.time() - start
                log(f"[Launcher] -> {desc} is ready! ({elapsed:.1f}s)")
                return True
        except Exception:
            time.sleep(0.5)
    log(f"[Launcher] -> {desc} timed out after {timeout}s!")
    if log_path:
        log(f"[Launcher] -> See details in log file: {log_path}")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Simulation Launcher")
    parser.add_argument(
        "--nlu",
        choices=["rule", "phobert"],
        default="rule",
        help="NLU engine to use ('rule' or 'phobert', default: rule)",
    )
    parser.add_argument(
        "--stt-engine",
        choices=["gipformer", "phoasr"],
        default=None,
        help="STT engine ('gipformer' INT8 CPU or 'phoasr' Whisper; default: auto = gipformer if INT8 present)",
    )
    parser.add_argument(
        "--stt-fp32",
        action="store_true",
        help="Use FP32 ONNX weights instead of INT8 for Gipformer STT",
    )
    parser.add_argument(
        "--with-tts",
        action="store_true",
        default=None,
        help="Force launch TTS server (port 8767). Default: auto-detect if VieNeu model is present",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable TTS server even if models are present (runs in subtitle fallback mode)",
    )
    parser.add_argument(
        "--godot",
        type=str,
        default=None,
        help="Path to Godot executable",
    )
    parser.add_argument(
        "--no-godot",
        action="store_true",
        help="Only launch backend servers without starting Godot",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Optional Godot scene to launch (e.g. res://tools/dialogue_batch.tscn)",
    )
    parser.add_argument(
        "--room-scene",
        type=str,
        default=None,
        help="Optional Room scene override passed to Godot main.gd as --room-scene=<path> (e.g. res://scenes/room_test.tscn)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default=None,
        help="Optional hospital_layout JSON passed to rl_policy_server.py as --layout <path> (e.g. src/training/hospital_layout_test.json)",
    )
    parser.add_argument(
        "--controller",
        choices=["fsm", "rl"],
        default=None,
        help="Robot navigation controller mode ('fsm' rule-based or 'rl' RLController + RLEnvBridge)",
    )
    parser.add_argument(
        "--rl-checkpoint",
        "--checkpoint",
        dest="rl_checkpoint",
        type=str,
        default=None,
        help="PPO checkpoint (.pt) served by rl_policy_server.py on port 8768 (default: experiments/checkpoints/PPOHospital-PureVisionV2_best.pt, pure vision 21-D V2, no LiDAR; also supports 59-D V3)",
    )
    parser.add_argument(
        "--policy",
        choices=["v2", "v3"],
        default=None,
        help="Shortcut for --rl-checkpoint: v2 = PPOHospital-PureVisionV2_best.pt (driving only, interaction by rules), "
             "v3 = PPOHospital-EngageV3_best.pt (learned facing / head tilt / asking, docs/RL_V3_DESIGN.md)",
    )
    parser.add_argument(
        "--solo-patient",
        "--solo_patient",
        "--solo",
        dest="solo_patient",
        action="store_true",
        help="Run simulation with exactly 1 active patient and robot spawning nearby (no doctor/crowd)",
    )
    parser.add_argument(
        "--escort-only",
        "--escort_only",
        "--escort",
        dest="escort_only",
        action="store_true",
        help="Patients strictly request escort to hospital clinic rooms across Floors 1, 2, and 3",
    )
    parser.add_argument(
        "--lag-prob",
        dest="lag_prob",
        type=float,
        default=None,
        help="Probability (0-1) that the escorted patient falls behind once per escort, to exercise robot reminders / "
             "'continue?' questions (docs/UPGRADE_HRI_PLAN.md). Default in Godot: 0.5",
    )
    parser.add_argument(
        "--no-face-paste",
        dest="no_face_paste",
        action="store_true",
        help="Do not paste real face photos on NPC heads (sim_vision/godot/scripts/npc_face.gd); default pastes them "
             "when sim_vision/godot/assets/textures/npc_faces/ exists",
    )
    parser.add_argument(
        "--depth-legacy",
        action="store_true",
        help="RL depth from the old single 0.35 m LiDAR plane only (default: LiDAR plane + front camera frustum, "
             "sim_vision/godot/scripts/robot.gd get_depth_readings); for A/B evaluation",
    )
    parser.add_argument(
        "--capture-hz",
        type=float,
        default=10.0,
        help="Front camera frames/s sent to YOLO with --controller rl (10 = as when training in Godot; 0 = Godot default 30)",
    )
    parser.add_argument(
        "--no-yolo",
        "--disconnect-yolo",
        dest="no_yolo",
        action="store_true",
        help="Skip starting the YOLO server to test robot behavior under complete camera/vision disconnection",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="",
        help="YOLO weights preset ('t2b', 'm2', 'v6') or .pt path (default: auto-select T2b.pt if present, else M2/v6)",
    )
    parser.add_argument(
        "--terminal-logs",
        action="store_true",
        help="Print server and Godot stdout/stderr to terminal instead of logging to .log files in logs/",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=str(REPO_ROOT / "logs"),
        help="Directory to store .log files for background servers and Godot (default: logs/)",
    )

    # Sanitize sys.argv against accidental quotes, trailing spaces, or Unicode dashes
    clean_argv: List[str] = []
    dash_chars = str.maketrans({
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\ufe58": "-",
        "\uff0d": "-",
    })
    for a in sys.argv[1:]:
        s = a.translate(dash_chars).strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1].strip()
        if s:
            clean_argv.append(s)

    args = parser.parse_args(clean_argv)
    if args.controller is None:
        args.controller = "rl" if (args.rl_checkpoint or args.policy) else "fsm"

    # Resolve (or interactively prompt for) Godot executable upfront before launching servers
    godot_exe: Optional[Path] = None
    if not args.no_godot:
        godot_exe = find_godot(args.godot)
        if not godot_exe and sys.stdin.isatty():
            try:
                user_path = input(
                    "[Launcher] Godot executable not found. "
                    "Enter path to Godot executable (or leave blank to abort): "
                )
            except EOFError:
                user_path = ""
            if user_path.strip():
                godot_exe = find_godot(user_path)
        if not godot_exe:
            log("[Launcher] ERROR: Could not find Godot executable.")
            log("          Please specify it using --godot <path_to_godot_exe>")
            log("          or set the GODOT_BIN or GODOT environment variable.")
            sys.exit(1)

    # Register exit hooks
    atexit.register(cleanup)
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    py_exe = find_python()
    log(f"[Launcher] Python executable: {py_exe}")

    sub_env = {**os.environ, "PYTHONUNBUFFERED": "1"}

    enable_file_logging = not args.terminal_logs
    log_dir = Path(args.log_dir).resolve()
    if enable_file_logging:
        log_dir.mkdir(parents=True, exist_ok=True)
        log(f"[Launcher] Logging to files in: {log_dir}")

    # 1. Start YOLO server (Port 8765)
    yolo_proc = None
    yolo_f, yolo_log_path = None, None
    if not args.no_yolo:
        yolo_f, yolo_log_path = get_log_handle("yolo", enable_file_logging, log_dir)
        log_info = f" (logging to {yolo_log_path.name})" if yolo_log_path else ""
        yolo_presets = {
            "m2": REPO_ROOT / "models" / "vision_three_detectors" / "tradeoff_M2" / "M2.pt",
            "t2b": REPO_ROOT / "models" / "vision_three_detectors" / "real_T2b" / "T2b.pt",
            "v6": REPO_ROOT / "models" / "yolo26n_hospital_robot_v6_best" / "yolo26n_hospital_robot_best_map92.6.pt",
        }
        if args.yolo_model:
            key = args.yolo_model.strip().lower()
            if key in yolo_presets:
                yolo_model_path = yolo_presets[key]
            else:
                cand = Path(args.yolo_model)
                yolo_model_path = cand if cand.is_absolute() or cand.is_file() else (REPO_ROOT / cand)
            if not yolo_model_path.is_file():
                log(f"[Launcher] ERROR: Requested YOLO model not found: {yolo_model_path}")
                cleanup()
                sys.exit(1)
        else:
            # Auto-select T2b (highest EXP-02 closed-loop score + real-scanned twin accuracy), falling back to M2/v6/COCO.
            yolo_candidates = [
                yolo_presets["t2b"],
                yolo_presets["m2"],
                yolo_presets["v6"],
                PYTHON_DIR / "yolo26n_hospital_robot_best_map92.6.pt",
                REPO_ROOT / "models" / "yolo26n" / "yolo26n.pt",  # YOLO26n base COCO (tạm)
                REPO_ROOT / "models" / "yolov8n" / "yolov8n.pt",
                PYTHON_DIR / "yolov8n.pt",
            ]
            yolo_model_path = next((p for p in yolo_candidates if p.is_file()), yolo_candidates[0])
        log(f"[Launcher] Starting YOLO server on port 8765 (model: {yolo_model_path.name}){log_info}...")
        yolo_proc = subprocess.Popen(
            [str(py_exe), "yolo_server.py", "--model", str(yolo_model_path)],
            cwd=PYTHON_DIR,
            env=sub_env,
            stdout=yolo_f if yolo_f else None,
            stderr=subprocess.STDOUT if yolo_f else None,
        )
        CHILD_PROCESSES.append(yolo_proc)
    else:
        log("[Launcher] [NO-YOLO MODE] Skipping YOLO server launch (camera vision disconnected).")

    # 2. Start STT + NLU server (Port 8766)
    stt_f, stt_log_path = get_log_handle("stt", enable_file_logging, log_dir)
    log_info = f" (logging to {stt_log_path.name})" if stt_log_path else ""
    stt_cmd = [str(py_exe), "-m", "voice.stt_server", "--nlu", args.nlu]
    if args.stt_engine:
        stt_cmd += ["--engine", args.stt_engine]
    if args.stt_fp32:
        stt_cmd.append("--fp32")
    log(f"[Launcher] Starting STT + NLU server on port 8766 (STT: {args.stt_engine or 'auto'}, NLU: {args.nlu}){log_info}...")
    stt_proc = subprocess.Popen(
        stt_cmd,
        cwd=PYTHON_DIR,
        env=sub_env,
        stdout=stt_f if stt_f else None,
        stderr=subprocess.STDOUT if stt_f else None,
    )
    CHILD_PROCESSES.append(stt_proc)

    # 3. TTS server (Port 8767) — auto-detected or explicitly enabled
    tts_onnx = REPO_ROOT / "models" / "Vie-neu-v3-turbo" / "onnx_update" / "vieneu_prefill.onnx"
    should_run_tts = (args.with_tts or (tts_onnx.is_file() and not args.no_tts)) and not args.no_tts

    tts_proc = None
    tts_log_path = None
    if should_run_tts:
        tts_py = find_tts_python(py_exe)
        tts_f, tts_log_path = get_log_handle("tts", enable_file_logging, log_dir)
        log_info = f" (logging to {tts_log_path.name})" if tts_log_path else ""
        log(f"[Launcher] Starting TTS server on port 8767 (VieNeu-TTS v3 Turbo){log_info} via {tts_py}...")
        tts_proc = subprocess.Popen(
            [str(tts_py), "-m", "tts.tts_server"],
            cwd=PYTHON_DIR,
            env=sub_env,
            stdout=tts_f if tts_f else None,
            stderr=subprocess.STDOUT if tts_f else None,
        )
        CHILD_PROCESSES.append(tts_proc)
    else:
        log("[Launcher] TTS server disabled/skipped. Simulation will run in subtitle fallback mode.")

    # 4. RL policy server (Port 8768) — PPO checkpoint lái robot trong Godot (--controller rl)
    rl_proc = None
    rl_log_path = None
    if args.controller == "rl":
        rl_f, rl_log_path = get_log_handle("rl_policy_server", enable_file_logging, log_dir)
        log_info = f" (logging to {rl_log_path.name})" if rl_log_path else ""
        rl_cmd = [str(py_exe), "rl_policy_server.py", "--trace"]
        if args.policy and not args.rl_checkpoint:
            name = {"v2": "PPOHospital-PureVisionV2_best.pt", "v3": "PPOHospital-EngageV3_best.pt"}[args.policy]
            args.rl_checkpoint = str(REPO_ROOT / "experiments" / "checkpoints" / name)
        if args.rl_checkpoint:
            rl_cmd += ["--checkpoint", str(Path(args.rl_checkpoint).resolve())]
        layout_info = ""
        if args.layout:
            layout_cand = Path(args.layout)
            layout_path = layout_cand.resolve() if layout_cand.is_absolute() or layout_cand.is_file() else (REPO_ROOT / layout_cand).resolve()
            if not layout_path.is_file():
                log(f"[Launcher] ERROR: Requested layout file not found: {layout_path}")
                cleanup()
                sys.exit(1)
            rl_cmd += ["--layout", str(layout_path)]
            layout_info = f", layout={layout_path.name}"
        log(f"[Launcher] Starting RL policy server on port 8768 ({args.rl_checkpoint or 'default checkpoint'}{layout_info}){log_info}...")
        rl_proc = subprocess.Popen(
            rl_cmd,
            cwd=PYTHON_DIR,
            env=sub_env,
            stdout=rl_f if rl_f else None,
            stderr=subprocess.STDOUT if rl_f else None,
        )
        CHILD_PROCESSES.append(rl_proc)

    # Wait for WebSocket servers to be healthy
    ok_yolo = True if args.no_yolo else wait_for_ws(8765, desc="YOLO Server", proc=yolo_proc, log_path=yolo_log_path)
    ok_stt = wait_for_ws(8766, desc="STT Server", proc=stt_proc, log_path=stt_log_path)
    if should_run_tts and tts_proc is not None:
        ok_tts = wait_for_ws(8767, desc="TTS Server", proc=tts_proc, log_path=tts_log_path)
        if not ok_tts:
            log("[Launcher] WARNING: TTS Server failed to bind on port 8767. Simulation will continue in subtitle fallback mode.")
    ok_rl = True
    if rl_proc is not None:
        ok_rl = wait_for_ws(8768, desc="RL Policy Server", proc=rl_proc, log_path=rl_log_path)
        if not ok_rl:
            log("[Launcher] ERROR: RL Policy Server (port 8768) failed to start or is not responding!")
            log("          Rule-based fallback is disabled. Aborting simulation launch.")

    if not ok_yolo or not ok_stt or not ok_rl:
        log("[Launcher] ERROR: One or more backend servers failed to start.")
        cleanup()
        sys.exit(1)

    log("[Launcher] All required backend servers are online.")

    if args.no_godot:
        log("[Launcher] Running in server-only mode. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        return

    # Launch pre-resolved Godot executable
    assert godot_exe is not None

    godot_f, godot_log_path = get_log_handle("godot", enable_file_logging, log_dir)
    log_info = f" (logging to {godot_log_path.name})" if godot_log_path else ""
    log(f"[Launcher] Launching Godot: {godot_exe} (controller={args.controller}){log_info}")
    godot_cmd = [str(godot_exe), "--path", str(GODOT_DIR)]
    if args.scene:
        godot_cmd.append(args.scene)
    extra_godot_args: List[str] = []
    if args.controller == "rl":
        extra_godot_args.append("--controller=rl")
    if args.room_scene:
        extra_godot_args.append(f"--room-scene={args.room_scene}")
        log(f"[Launcher] Room scene override active: {args.room_scene}")
    if args.solo_patient:
        extra_godot_args.append("--solo-patient")
        log("[Launcher] Solo Patient Mode active: 1 patient only, robot nearby spawn, no extra crowd.")
    if args.escort_only:
        extra_godot_args.append("--escort-only")
        log("[Launcher] Escort Only Mode active: Patients strictly request escort to clinic rooms across Floors 1-3.")
    if args.no_face_paste:
        extra_godot_args.append("--no-face-paste")
    if args.depth_legacy:
        extra_godot_args.append("--depth-legacy")
    if args.lag_prob is not None:
        extra_godot_args.append(f"--lag-prob={args.lag_prob}")
    if args.controller == "rl" and args.capture_hz > 0:
        # Camera trước gửi YOLO cùng tần số lúc train trong Godot (src/training/train_godot_v3.py --capture-hz)
        extra_godot_args.append(f"--capture-hz={args.capture_hz}")
    if extra_godot_args:
        godot_cmd.append("--")
        godot_cmd.extend(extra_godot_args)

    godot_proc = subprocess.Popen(
        godot_cmd,
        stdout=godot_f if godot_f else None,
        stderr=subprocess.STDOUT if godot_f else None,
    )
    CHILD_PROCESSES.append(godot_proc)

    try:
        godot_proc.wait()
        log(f"[Launcher] Godot exited with code {godot_proc.returncode}.")
    except KeyboardInterrupt:
        log("\n[Launcher] Interrupted by user.")
    finally:
        cleanup()


if __name__ == "__main__":
    main()
