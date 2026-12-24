"""EXP-02 Runner: Sequential fixed-seed Godot RL evaluation across Vision detectors (v6, M2, T2b).

Crash/sleep-safe by default:
- Auto-resumes from completed eval episodes already saved in experiments/vision_rl_benchmark/<det>/runs/*/metrics.jsonl.
- Snapshots summary.json + comparison figure after every detector completes and in finally on interruption.

Usage:
    python experiments/vision_rl_benchmark/run_benchmark.py
    python experiments/vision_rl_benchmark/run_benchmark.py --detectors v6 M2 --episodes 6 --eval-envs 1
    python experiments/vision_rl_benchmark/run_benchmark.py --download --no-resume --episodes 6
"""

from __future__ import annotations

import argparse
import json
import shutil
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


def count_completed_episodes(
    det_dir: Path,
    init: str | None = None,
    seed: int | None = None,
    target_episodes: int | None = None,
) -> int:
    runs_dir = det_dir / "runs"
    if not runs_dir.is_dir():
        return 0
    norm_init = Path(init).as_posix() if init is not None else None
    total = 0
    for mp in runs_dir.glob("*/metrics.jsonl"):
        run_args: dict | None = None
        ep_count = 0
        for line in mp.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "args" in rec and isinstance(rec["args"], dict):
                run_args = rec["args"]
                continue
            ep = rec.get("episode")
            if isinstance(ep, dict) and ep.get("kind") == "eval" and not ep.get("short"):
                ep_count += 1
        if ep_count == 0:
            continue
        if norm_init is not None:
            rec_init = run_args.get("init") if run_args else None
            if not rec_init or Path(str(rec_init)).as_posix() != norm_init:
                continue
        if seed is not None:
            rec_seed = run_args.get("seed") if run_args else None
            if rec_seed is None:
                continue
            try:
                rec_seed_i = int(rec_seed)
            except (TypeError, ValueError):
                continue
            if target_episodes is None:
                if rec_seed_i != seed:
                    continue
            elif not (seed <= rec_seed_i < seed + target_episodes):
                continue
        total += ep_count
    return total


def ensure_weights(detectors: list[str], hf_repo: str) -> None:
    from huggingface_hub import hf_hub_download

    for key in detectors:
        spec = DETECTORS[key]
        dst = REPO_ROOT / spec["model"]
        if dst.is_file():
            print(f"[weights] {key}: OK ({dst})")
            continue
        print(f"[weights] {key}: downloading {spec['hf_file']} from {hf_repo} ...")
        downloaded = Path(hf_hub_download(repo_id=hf_repo, filename=spec["hf_file"], local_dir=str(REPO_ROOT)))
        if not dst.is_file() and downloaded.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, dst)
        if not dst.is_file():
            raise FileNotFoundError(f"Expected weight file not found after download: {dst}")


def run_analyze(target_episodes: int) -> int:
    analyze_script = OUT_ROOT / "analyze_benchmark.py"
    if not analyze_script.is_file():
        return 0
    return subprocess.call(
        [sys.executable, str(analyze_script), "--target-episodes", str(target_episodes)],
        cwd=str(REPO_ROOT),
    )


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
    p.add_argument("--no-resume", action="store_true", help="Ignore previously completed episodes and run full count")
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

    exit_code = 0
    try:
        for key in args.detectors:
            spec = DETECTORS[key]
            out_dir = OUT_ROOT / key
            done = (
                0
                if args.no_resume
                else count_completed_episodes(out_dir, init=args.init, seed=args.seed, target_episodes=args.episodes)
            )
            if done >= args.episodes:
                print(f"\n[resume] {key}: already has {done}/{args.episodes} completed shifts -> skipping")
                continue

            remaining = args.episodes - done
            run_seed = args.seed + done
            cmd = [
                sys.executable,
                "-m",
                "src.training.train_godot_v3",
                "--eval-only",
                "--eval-envs",
                str(args.eval_envs),
                "--eval-episodes",
                str(remaining),
                "--seed",
                str(run_seed),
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

            print(f"\n=== Running {key}: {spec['label']} (remaining={remaining}, done={done}, seed={run_seed}) ===")
            print("CMD:", " ".join(cmd))
            rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
            if not args.skip_analyze:
                run_analyze(args.episodes)
            if rc != 0:
                print(f"[ERROR] Detector {key} failed with exit code {rc}")
                exit_code = rc
                return exit_code
    finally:
        if not args.skip_analyze:
            run_analyze(args.episodes)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
