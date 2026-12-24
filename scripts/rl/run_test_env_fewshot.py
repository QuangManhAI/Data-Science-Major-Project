"""Launch Few-Shot adapted RL inference on the unseen EXP-01 Test Hospital (T4: room_test.tscn).

Wraps run_simulation.py with the exact room scene, NavGrid layout, and adapted checkpoint
needed to record Video 2 (Few-Shot adaptation demo in the unseen test hospital).

Usage:
    python scripts/rl/run_test_env_fewshot.py
    python scripts/rl/run_test_env_fewshot.py --shot 15
    python scripts/rl/run_test_env_fewshot.py --shot 5 --no-tts
    python scripts/rl/run_test_env_fewshot.py --dry-run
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

SHOT_CHECKPOINTS = {
    5: (
        REPO_ROOT
        / "experiments"
        / "generalization_test"
        / "fewshot"
        / "runs"
        / "20261209_173007_PPOHospital-EngageV3-Godot"
        / "checkpoints"
        / "PPOHospital-EngageV3-Godot_u0003.pt"
    ),
    15: (
        REPO_ROOT
        / "experiments"
        / "generalization_test"
        / "fewshot"
        / "runs"
        / "20261209_173007_PPOHospital-EngageV3-Godot"
        / "checkpoints"
        / "PPOHospital-EngageV3-Godot_u0008.pt"
    ),
    30: (
        REPO_ROOT
        / "experiments"
        / "generalization_test"
        / "fewshot"
        / "runs"
        / "20261209_204916_PPOHospital-EngageV3-Godot"
        / "checkpoints"
        / "PPOHospital-EngageV3-Godot_u0008.pt"
    ),
}

EXP01_REFERENCE = {
    5: "T4 score=+1.81 +/- 16.58 | helped=1.33/ep | collisions=4.17 | stagnation=4.67 (P1 u0003, 12,294 steps)",
    15: "T4 score=+0.28 +/- 14.78 | helped=1.67/ep | collisions=5.33 | stagnation=3.17 (P1 u0008, 32,777 steps)",
    30: "T4 score=+4.62 +/- 16.04 | helped=1.50/ep | collisions=3.83 | stagnation=3.33 | T0 forgetting=+51.83 (P2 u0008, 65,545 steps)",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Few-Shot adapted RL inference in the unseen test hospital (room_test.tscn)."
    )
    parser.add_argument(
        "--shot",
        type=int,
        choices=sorted(SHOT_CHECKPOINTS.keys()),
        default=30,
        help="Few-shot adaptation checkpoint from EXP-01 (5, 15, or 30 episodes; default: 30).",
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
        default="logs/test_env_fewshot",
        help="Log directory passed to run_simulation.py (default: logs/test_env_fewshot).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved run_simulation.py command and exit without launching.",
    )
    args, extra_args = parser.parse_known_args()

    ckpt_path = SHOT_CHECKPOINTS[args.shot]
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
    print(f"EXP-01 TEST ENV DEMO — FEW-SHOT ({args.shot}-SHOT, UNSEEN T4 HOSPITAL)")
    print(f"  Shot       : {args.shot}")
    print(f"  Checkpoint : {ckpt_path}")
    print(f"  Room scene : {ROOM_SCENE}")
    print(f"  Layout JSON: {LAYOUT_PATH}")
    print(f"  NLU / Lag  : {args.nlu} / {args.lag_prob}")
    print(f"  Logs       : {log_dir}")
    print(f"  EXP-01 Ref : {EXP01_REFERENCE[args.shot]}")
    print("=" * 72)

    if args.dry_run:
        print("[DRY-RUN] Command:")
        print("  " + " ".join(shlex.quote(part) for part in cmd))
        return 0

    return subprocess.run(cmd, cwd=REPO_ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
