"""EXP-02 Runner: Sequential fixed-seed Godot RL evaluation across Vision detectors (v6, M2, T2b).

Usage:
    python experiments/vision_rl_benchmark/run_benchmark.py
    python experiments/vision_rl_benchmark/run_benchmark.py --detectors v6 M2 --episodes 6 --eval-envs 1
    python experiments/vision_rl_benchmark/run_benchmark.py --download --episodes 6 --eval-envs 2
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO_ROOT / "experiments" / "vision_rl_benchmark"

DETECTORS: dict[str, dict[str, str]] = {
    "v6": {
        "model": "models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt",
        "hf_file": "models/vision_three_detectors/sim_v6/sim_v6.pt",
        "label": "YOLO26n v6 (17-class Sim)",
    },
    "M2": {
        "model": "models/vision_three_detectors/tradeoff_M2/M2.pt",
        "hf_file": "models/vision_three_detectors/tradeoff_M2/M2.pt",
        "label": "YOLO26n M2 (17-class Hybrid)",
    },
    "T2b": {
        "model": "models/vision_three_detectors/real_T2b/T2b.pt",
        "hf_file": "models/vision_three_detectors/real_T2b/T2b.pt",
        "label": "YOLO26s T2b (2-class Real)",
    },
}


def ensure_weights(detectors: list[str], hf_repo: str) -> None:
    from huggingface_hub import hf_hub_download

    for key in detectors:
        spec = DETECTORS[key]
        dst = REPO_ROOT / spec["model"]
        if dst.is_file():
            print(f"[weights] {key}: OK ({dst})")
            continue
        print(f"[weights] {key}: downloading {spec['hf_file']} from {hf_repo} ...")
        hf_hub_download(repo_id=hf_repo, filename=spec["hf_file"], local_dir=str(REPO_ROOT))
        if not dst.is_file():
            raise FileNotFoundError(f"Expected weight file not found after download: {dst}")


def main() -> int:
    p = argparse.ArgumentParser(description="Run EXP-02 Vision x RL benchmark in Godot")
    p.add_argument("--detectors", nargs="+", default=["v6", "M2", "T2b"], choices=list(DETECTORS.keys()))
    p.add_argument("--init", default="experiments/checkpoints/PPOHospital-EngageV3_best.pt")
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--eval-envs", type=int, default=1)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--shift-s", type=float, default=480.0)
    p.add_argument("--capture-hz", type=float, default=10.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--nlu", default="phobert", choices=["phobert", "rule"])
    p.add_argument("--room-scene", default="")
    p.add_argument("--layout", default="")
    p.add_argument("--download", action="store_true", help="Download missing M2/T2b weights from HF first")
    p.add_argument("--hf-repo", default="ManhQuangAI/Robot-tics")
    p.add_argument("--skip-analyze", action="store_true")
    args = p.parse_args()

    if args.download:
        ensure_weights(args.detectors, args.hf_repo)

    for key in args.detectors:
        model_path = REPO_ROOT / DETECTORS[key]["model"]
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Missing weights for {key}: {model_path}. Re-run with --download or place weights manually."
            )

    for key in args.detectors:
        spec = DETECTORS[key]
        out_dir = OUT_ROOT / key
        cmd = [
            sys.executable,
            "-m",
            "src.training.train_godot_v3",
            "--eval-only",
            "--eval-envs",
            str(args.eval_envs),
            "--eval-episodes",
            str(args.episodes),
            "--seed",
            str(args.seed),
            "--shift-s",
            str(args.shift_s),
            "--capture-hz",
            str(args.capture_hz),
            "--fps",
            str(args.fps),
            "--nlu",
            args.nlu,
            "--init",
            args.init,
            "--yolo-model",
            spec["model"],
            "--out",
            str(out_dir),
        ]
        if args.room_scene:
            cmd += ["--room-scene", args.room_scene]
        if args.layout:
            cmd += ["--layout", args.layout]

        print(f"\n=== Running {key}: {spec['label']} ===")
        print("CMD:", " ".join(cmd))
        rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
        if rc != 0:
            print(f"[ERROR] Detector {key} failed with exit code {rc}")
            return rc

    if not args.skip_analyze:
        analyze_script = OUT_ROOT / "analyze_benchmark.py"
        if analyze_script.is_file():
            return subprocess.call([sys.executable, str(analyze_script)], cwd=str(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
