"""Launch Zero-Shot RL inference on the unseen EXP-01 Test Hospital (T4: room_test.tscn).

Wraps run_simulation.py with the exact room scene, NavGrid layout, and checkpoint
needed to record Video 1 (Zero-Shot generalization demo in the unseen test hospital).

Usage:
    python scripts/rl/run_test_env_zeroshot.py
    python scripts/rl/run_test_env_zeroshot.py --model sim
    python scripts/rl/run_test_env_zeroshot.py --no-tts --solo-patient
    python scripts/rl/run_test_env_zeroshot.py --dry-run
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = REPO_ROOT / "run_simulation.py"
ROOM_SCENE = "res://scenes/room_test.tscn"
ROOM_SCENE_FILE = REPO_ROOT / "sim_vision" / "godot" / "scenes" / "room_test.tscn"
LAYOUT_PATH = REPO_ROOT / "src" / "training" / "hospital_layout_test.json"

CHECKPOINTS = {
    "godot": REPO_ROOT / "experiments" / "checkpoints" / "PPOHospital-EngageV3_best.pt",
    "sim": REPO_ROOT / "experiments" / "checkpoints" / "PPOHospital-EngageV3_round11c_59d.pt",
}

EXP01_REFERENCE = {
    "godot": "T4 score=-5.00 +/- 12.93 | helped=1.00/ep | collisions=3.33 | stagnation=5.83 (from EXP-01)",
    "sim": "T4 score=+0.64 +/- 3.63 | helped=1.50/ep | collisions=4.83 | stagnation=4.17 (from EXP-01)",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Zero-Shot RL inference in the unseen test hospital (room_test.tscn)."
    )
    parser.add_argument(
        "--model",
        choices=sorted(CHECKPOINTS.keys()),
        default="godot",
        help="Zero-shot checkpoint: 'godot' (PPOHospital-EngageV3_best.pt, primary EXP-01 target) "
        "or 'sim' (PPOHospital-EngageV3_round11c_59d.pt, Python-only baseline). Default: godot.",
    )
    parser.add_argument(
        "--nlu",
        choices=["phobert", "rule"],
        default="phobert",
        help="NLU engine passed to run_simulation.py (default: phobert).",
    )
    parser.add_argument(
        "--lag-prob",
        type=float,
        default=0.8,
        help="Patient lag probability matching EXP-01 T4 protocol (default: 0.8).",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs/test_env_zeroshot",
        help="Log directory passed to run_simulation.py (default: logs/test_env_zeroshot).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved run_simulation.py command and exit without launching.",
    )
    args, extra_args = parser.parse_known_args()

    ckpt_path = CHECKPOINTS[args.model]
    log_dir = Path(args.log_dir)
    if not log_dir.is_absolute():
        log_dir = REPO_ROOT / log_dir

    missing = [p for p in (LAUNCHER, ROOM_SCENE_FILE, LAYOUT_PATH, ckpt_path) if not p.is_file()]
    if missing:
        for p in missing:
            print(f"[ERROR] Missing required file: {p}", file=sys.stderr)
        return 1

    cmd = [
        sys.executable,
        str(LAUNCHER),
        "--controller",
        "rl",
        "--rl-checkpoint",
        str(ckpt_path),
        "--room-scene",
        ROOM_SCENE,
        "--layout",
        str(LAYOUT_PATH),
        "--nlu",
        args.nlu,
        "--lag-prob",
        str(args.lag_prob),
        "--log-dir",
        str(log_dir),
        *extra_args,
    ]

    print("=" * 72)
    print("EXP-01 TEST ENV DEMO — ZERO-SHOT (UNSEEN T4 HOSPITAL)")
    print(f"  Model      : {args.model}")
    print(f"  Checkpoint : {ckpt_path}")
    print(f"  Room scene : {ROOM_SCENE}")
    print(f"  Layout JSON: {LAYOUT_PATH}")
    print(f"  NLU / Lag  : {args.nlu} / {args.lag_prob}")
    print(f"  Logs       : {log_dir}")
    print(f"  EXP-01 Ref : {EXP01_REFERENCE[args.model]}")
    print("=" * 72)

    if args.dry_run:
        print("[DRY-RUN] Command:")
        print("  " + " ".join(shlex.quote(part) for part in cmd))
        return 0

    return subprocess.run(cmd, cwd=REPO_ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
