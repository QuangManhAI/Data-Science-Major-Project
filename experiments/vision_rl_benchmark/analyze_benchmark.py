"""EXP-02 Analysis: Aggregate Godot RL evaluation metrics across Vision detectors (v6, M2, T2b).

Reads the latest run with valid episodes under experiments/vision_rl_benchmark/{v6,M2,T2b}/runs/,
evaluates the pre-registered <= 15% degradation go/no-go rule vs v6 baseline, saves summary.json,
and generates figures/fig_vision_rl_benchmark.png.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = REPO_ROOT / "experiments" / "vision_rl_benchmark"
DETECTORS = ["v6", "M2", "T2b"]
DISPLAY_NAMES = {
    "v6": "v6 (Sim 17-cls)",
    "M2": "M2 (Hybrid 17-cls)",
    "T2b": "T2b (Real 2-cls)",
}
COLORS = {
    "v6": "#2563EB",
    "M2": "#059669",
    "T2b": "#DC2626",
}

INFER_RE = re.compile(r"infer_ms=([0-9]+(?:\.[0-9]+)?)")
MODEL_RE = re.compile(r"loaded model (.+?) on (\S+)")


def find_latest_run(det_dir: Path) -> Path | None:
    runs_dir = det_dir / "runs"
    if not runs_dir.is_dir():
        return None
    candidates = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and (d / "metrics.jsonl").is_file()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for c in candidates:
        eps = load_episodes(c / "metrics.jsonl")
        if eps:
            return c
    return candidates[0] if candidates else None


def load_episodes(metrics_path: Path) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    if not metrics_path.is_file():
        return eps
    for line in metrics_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ep = rec.get("episode")
        if isinstance(ep, dict) and ep.get("kind") == "eval" and not ep.get("short"):
            eps.append(ep)
    return eps


def parse_yolo_log(run_dir: Path) -> dict[str, Any]:
    logs_dir = run_dir / "logs"
    infer_ms: list[float] = []
    loaded_model = ""
    device = ""
    if logs_dir.is_dir():
        for lp in sorted(logs_dir.glob("yolo_*.log")):
            for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                m_mod = MODEL_RE.search(line)
                if m_mod and not loaded_model:
                    loaded_model = m_mod.group(1)
                    device = m_mod.group(2)
                m_inf = INFER_RE.search(line)
                if m_inf:
                    infer_ms.append(float(m_inf.group(1)))
    return {
        "loaded_model": loaded_model,
        "device": device,
        "n_frames": len(infer_ms),
        "infer_ms_mean": round(float(np.mean(infer_ms)), 2) if infer_ms else None,
        "infer_ms_std": round(float(np.std(infer_ms)), 2) if infer_ms else None,
        "infer_ms_p95": round(float(np.percentile(infer_ms, 95)), 2) if infer_ms else None,
    }


def summarize_detector(key: str, run_dir: Path | None) -> dict[str, Any]:
    if run_dir is None:
        return {"detector": key, "status": "missing", "n_episodes": 0}
    eps = load_episodes(run_dir / "metrics.jsonl")
    yolo_info = parse_yolo_log(run_dir)
    if not eps:
        return {
            "detector": key,
            "status": "no_completed_episodes",
            "run_dir": str(run_dir.relative_to(REPO_ROOT)),
            "n_episodes": 0,
            "yolo": yolo_info,
        }

    metric_keys = [
        "score",
        "return",
        "helped",
        "delivered",
        "task_started",
        "spotted",
        "ask_wasted",
        "reengaged",
        "escort_given_up",
        "collisions",
        "stagnation",
        "wall_s",
    ]
    agg: dict[str, dict[str, float]] = {}
    for mk in metric_keys:
        vals = [float(e.get(mk, 0.0)) for e in eps]
        agg[mk] = {
            "mean": round(float(np.mean(vals)), 3),
            "std": round(float(np.std(vals, ddof=0)), 3),
            "min": round(float(np.min(vals)), 3),
            "max": round(float(np.max(vals)), 3),
            "values": [round(v, 3) for v in vals],
        }

    return {
        "detector": key,
        "status": "ok",
        "run_dir": str(run_dir.relative_to(REPO_ROOT)),
        "n_episodes": len(eps),
        "metrics": agg,
        "yolo": yolo_info,
    }


def evaluate_go_nogo(
    base: dict[str, Any],
    cand: dict[str, Any],
    max_drop_pct: float = 15.0,
) -> dict[str, Any]:
    if base.get("status") != "ok" or cand.get("status") != "ok":
        return {"verdict": "INCOMPLETE", "reason": "Missing completed baseline or candidate episodes"}

    b_help = base["metrics"]["helped"]["mean"]
    c_help = cand["metrics"]["helped"]["mean"]
    b_score = base["metrics"]["score"]["mean"]
    c_score = cand["metrics"]["score"]["mean"]
    b_coll = base["metrics"]["collisions"]["mean"]
    c_coll = cand["metrics"]["collisions"]["mean"]
    b_waste = base["metrics"]["ask_wasted"]["mean"]
    c_waste = cand["metrics"]["ask_wasted"]["mean"]

    help_delta_pct = ((c_help - b_help) / abs(b_help) * 100.0) if abs(b_help) > 1e-9 else (0.0 if abs(c_help) <= 1e-9 else 100.0)
    score_delta_pct = ((c_score - b_score) / abs(b_score) * 100.0) if abs(b_score) > 1e-9 else 0.0

    help_ok = (c_help >= b_help) or (help_delta_pct >= -max_drop_pct)
    score_ok = (c_score >= b_score) or (score_delta_pct >= -max_drop_pct)
    coll_spike = c_coll > max(b_coll * 1.5, b_coll + 5.0)
    waste_spike = c_waste > max(b_waste * 1.5, b_waste + 2.0)

    passed = help_ok and score_ok and not coll_spike and not waste_spike
    return {
        "verdict": "PASS_NO_RETRAIN" if passed else "RETRAIN_OR_FINETUNE_NEEDED",
        "helped_delta_pct": round(help_delta_pct, 2),
        "score_delta_pct": round(score_delta_pct, 2),
        "collisions_delta": round(c_coll - b_coll, 2),
        "ask_wasted_delta": round(c_waste - b_waste, 2),
        "checks": {
            "helped_within_threshold": help_ok,
            "score_within_threshold": score_ok,
            "no_collision_spike": not coll_spike,
            "no_wasted_ask_spike": not waste_spike,
        },
    }


def make_figure(results: dict[str, dict[str, Any]], out_png: Path) -> None:
    valid_keys = [k for k in DETECTORS if results[k].get("status") == "ok"]
    if not valid_keys:
        return

    panels = [
        ("score", "Episode Score (higher is better)"),
        ("helped", "Patients Helped / Shift"),
        ("ask_wasted", "Wasted Asks / Shift (lower is better)"),
        ("collisions", "Collisions / Shift (lower is better)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), dpi=160)
    fig.suptitle(
        "EXP-02: RL Policy (PPOHospital-EngageV3_best) Sensitivity Across Vision Detectors",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(valid_keys))
    labels = [DISPLAY_NAMES[k] for k in valid_keys]
    colors = [COLORS[k] for k in valid_keys]

    for ax, (mk, title) in zip(axes.flat, panels):
        means = [results[k]["metrics"][mk]["mean"] for k in valid_keys]
        stds = [results[k]["metrics"][mk]["std"] for k in valid_keys]
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.82, width=0.55, edgecolor="#1F2937")
        for i, k in enumerate(valid_keys):
            vals = results[k]["metrics"][mk]["values"]
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter(np.full(len(vals), x[i]) + jitter, vals, color="#111827", s=26, zorder=5, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.axhline(0, color="#6B7280", linewidth=0.8, alpha=0.6)
        for bar, m in zip(bars, means):
            va = "bottom" if m >= 0 else "top"
            offset = 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0] + 1e-6)
            y_pos = m + offset if m >= 0 else m - offset
            ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{m:.2f}", ha="center", va=va, fontsize=9, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved figure -> {out_png}")


def main() -> int:
    p = argparse.ArgumentParser(description="Analyze EXP-02 Vision x RL benchmark results")
    p.add_argument("--root", type=Path, default=BENCH_ROOT)
    p.add_argument("--threshold-pct", type=float, default=15.0)
    args = p.parse_args()

    results: dict[str, dict[str, Any]] = {}
    for key in DETECTORS:
        run_dir = find_latest_run(args.root / key)
        results[key] = summarize_detector(key, run_dir)

    comparisons = {}
    for cand in ("M2", "T2b"):
        comparisons[f"{cand}_vs_v6"] = evaluate_go_nogo(results["v6"], results[cand], args.threshold_pct)

    summary = {
        "threshold_drop_pct": args.threshold_pct,
        "detectors": results,
        "comparisons": comparisons,
    }
    out_json = args.root / "summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[summary] Saved -> {out_json}")

    make_figure(results, args.root / "figures" / "fig_vision_rl_benchmark.png")

    print("\n=== EXP-02 Summary ===")
    for key in DETECTORS:
        r = results[key]
        if r.get("status") != "ok":
            print(f"  {key:4s}: {r.get('status')} (n={r.get('n_episodes', 0)})")
            continue
        m = r["metrics"]
        y = r["yolo"]
        print(
            f"  {key:4s} (n={r['n_episodes']}): "
            f"score={m['score']['mean']:+.2f}±{m['score']['std']:.2f} | "
            f"helped={m['helped']['mean']:.2f}±{m['helped']['std']:.2f} | "
            f"wasted={m['ask_wasted']['mean']:.2f} | "
            f"coll={m['collisions']['mean']:.2f} | "
            f"yolo_ms={y.get('infer_ms_mean')}"
        )
    for cname, comp in comparisons.items():
        print(f"  {cname}: {comp['verdict']} ({comp})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
