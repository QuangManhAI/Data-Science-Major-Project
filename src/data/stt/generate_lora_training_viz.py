"""Generate LoRA fine-tuning, Optuna HPO, and unseen-speaker evaluation visualizations.

Outputs under `docs/progress/audio_data_mining/figures/07_lora_training_results/`:
  1. `01_optuna_and_training_curve.png` — Optuna 6 trials & 13-epoch Val WER progression
  2. `02_baseline_vs_lora_overall_and_mode.png` — Overall Val/Test/Human-95 & mode/region gains
  3. `03_unseen_speaker_breakdown_and_errors.png` — Unseen-speaker WER & 265-clip sample outcomes
  4. `04_4fold_speaker_grouped_cv.png` — 4-Fold Speaker-Grouped CV across 18 unseen speakers

Also prints exact sample-level Test outcome counts and real improved / error examples.

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/generate_lora_training_viz.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
EVAL_DIR = REPO / "data" / "audio" / "artifacts" / "evaluation"
BASE_JSON = EVAL_DIR / "phoasr_baseline_gold_val_test.json"
LORA_JSON = EVAL_DIR / "phoasr_lora_gold_val_test.json"
CV_JSON = EVAL_DIR / "phoasr_lora_cv_4fold_summary.json"
COMPARE_CSV = EVAL_DIR / "phoasr_lora_test_predictions_compare.csv"
FIG_DIR = REPO / "docs" / "progress" / "audio_data_mining" / "figures" / "07_lora_training_results"

# Verified Colab Optuna complete trials & 13-epoch Final Training logs (reported by user)
OPTUNA_TRIALS = [
    {"trial": "Trial 0\n(r=32, a=64)", "wer_pct": 6.114},
    {"trial": "Trial 5\n(r=16, a=16)", "wer_pct": 6.460},
    {"trial": "Trial 1\n(r=8, a=32)", "wer_pct": 7.742},
    {"trial": "Trial 4\n(r=8, a=16)", "wer_pct": 8.432},
    {"trial": "Trial 3\n(r=8, a=16)", "wer_pct": 9.862},
    {"trial": "Trial 6\n(r=8, a=16)", "wer_pct": 10.602},
]

FINAL_EPOCH_WERS = [
    (1, 10.80),
    (2, 9.27),
    (3, 7.25),
    (4, 7.50),
    (5, 7.35),
    (6, 6.56),
    (7, 6.02),
    (8, 5.42),
    (9, 4.93),
    (10, 5.47),
    (11, 5.13),
    (12, 5.08),
    (13, 4.93),
]


def make_fig1_optuna_and_curve(val_base_wer: float) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=160)
    fig.suptitle(
        "Optuna HPO Search & Final LoRA Training Progression (Colab Tesla T4 — Validation Set N=255)",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Optuna completed trials
    labels = [t["trial"] for t in OPTUNA_TRIALS]
    wers = [t["wer_pct"] for t in OPTUNA_TRIALS]
    cols = ["#16a34a" if i == 0 else "#0284c7" for i in range(len(OPTUNA_TRIALS))]
    y = np.arange(len(labels))
    bars = ax1.barh(y, wers, color=cols, edgecolor="#0f172a", linewidth=0.7)
    ax1.axvline(val_base_wer, color="#ef4444", linestyle="--", linewidth=1.4, label=f"Zero-Shot Baseline ({val_base_wer:.2f}%)")
    for b, v in zip(bars, wers):
        ax1.text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontweight="bold", fontsize=9.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 18.2)
    ax1.set_xlabel("Validation WER (%)")
    ax1.set_title("Optuna Complete Trials Ranked (Trial 0 Selected)")
    ax1.legend(fontsize=8.5, loc="lower right")
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: 13-epoch Final training Val WER
    eps = [x[0] for x in FINAL_EPOCH_WERS]
    ewers = [x[1] for x in FINAL_EPOCH_WERS]
    ax2.plot(eps, ewers, marker="o", linewidth=2.2, color="#0284c7", label="Colab Final Run Val WER (%)")
    ax2.scatter([9], [4.93], s=140, color="#16a34a", zorder=5, label="Best Checkpoint (Epoch 9: 4.93%)")
    ax2.axvline(9, color="#16a34a", linestyle=":", linewidth=1.3)
    ax2.axvline(13, color="#f59e0b", linestyle="-.", linewidth=1.3, label="Early Stopping (Epoch 13, patience=4)")
    ax2.axhline(val_base_wer, color="#ef4444", linestyle="--", linewidth=1.4, label=f"Zero-Shot Baseline ({val_base_wer:.2f}%)")
    for e, w in zip(eps, ewers):
        if e in (1, 3, 6, 9, 13):
            ax2.annotate(f"{w:.2f}%", (e, w), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(eps)
    ax2.set_ylim(3.5, 17.2)
    ax2.set_xlabel("Epoch (Trial 0 Best Params: r=32, alpha=64, lr=5.13e-4)")
    ax2.set_ylabel("Validation WER (%)")
    ax2.set_title("Final Training Validation WER Trajectory")
    ax2.legend(fontsize=8.3, loc="upper right")
    ax2.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "01_optuna_and_training_curve.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig2_overall_and_mode(base_j: dict, lora_j: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=160)
    fig.suptitle(
        "Offline RTX 4060 Evaluation: Zero-Shot PhoASR Baseline vs. Hospital LoRA (Test WER 8.22% -> 1.96%)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Overall WER across Val / Test / Human-95
    ax = axes[0]
    splits = ["Validation\n(N=255)", "Test (Unseen)\n(N=265)", "Human-95\n(N=95)"]
    skeys = ["validation", "test", "human_gold_95"]
    b_wer = [base_j["splits"][k]["vs_verified_gt"]["wer_pct"] for k in skeys]
    l_wer = [lora_j["splits"][k]["vs_verified_gt"]["wer_pct"] for k in skeys]
    x = np.arange(len(splits))
    w = 0.35
    bars1 = ax.bar(x - w / 2, b_wer, w, color="#94a3b8", label="Zero-Shot Baseline")
    bars2 = ax.bar(x + w / 2, l_wer, w, color="#16a34a", label="Fine-Tuned LoRA")
    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, max(b_wer) * 1.24)
    ax.set_ylabel("WER (%) — Lower is Better")
    ax.set_title("Overall WER Across Evaluation Sets")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exact Match %
    ax = axes[1]
    b_em = [base_j["splits"][k]["vs_verified_gt"]["exact_match_pct"] for k in skeys]
    l_em = [lora_j["splits"][k]["vs_verified_gt"]["exact_match_pct"] for k in skeys]
    bars1 = ax.bar(x - w / 2, b_em, w, color="#f59e0b", label="Zero-Shot Baseline")
    bars2 = ax.bar(x + w / 2, l_em, w, color="#0284c7", label="Fine-Tuned LoRA")
    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Sentence Exact Match (%) — Higher is Better")
    ax.set_title("Exact Sentence Accuracy Improvement")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Test Set Breakdown by Mode & Region
    ax = axes[2]
    cats = ["Natural (_n)\n(N=116)", "Read (_r)\n(N=149)", "South (Nam)\n(N=160)", "Central (Trung)\n(N=70)", "North (Bac)\n(N=10)", "Child (10yo)\n(N=25)"]
    b_vals = [
        base_j["splits"]["test"]["by_recording_mode"]["n"]["wer_pct"],
        base_j["splits"]["test"]["by_recording_mode"]["r"]["wer_pct"],
        base_j["splits"]["test"]["by_region"]["Nam"]["wer_pct"],
        base_j["splits"]["test"]["by_region"]["Trung"]["wer_pct"],
        base_j["splits"]["test"]["by_region"]["Bac"]["wer_pct"],
        base_j["splits"]["test"]["by_region"]["unknown"]["wer_pct"],
    ]
    l_vals = [
        lora_j["splits"]["test"]["by_recording_mode"]["n"]["wer_pct"],
        lora_j["splits"]["test"]["by_recording_mode"]["r"]["wer_pct"],
        lora_j["splits"]["test"]["by_region"]["Nam"]["wer_pct"],
        lora_j["splits"]["test"]["by_region"]["Trung"]["wer_pct"],
        lora_j["splits"]["test"]["by_region"]["Bac"]["wer_pct"],
        lora_j["splits"]["test"]["by_region"]["unknown"]["wer_pct"],
    ]
    xc = np.arange(len(cats))
    bars1 = ax.bar(xc - w / 2, b_vals, w, color="#94a3b8", label="Baseline")
    bars2 = ax.bar(xc + w / 2, l_vals, w, color="#16a34a", label="LoRA")
    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(0, max(b_vals) * 1.24)
    ax.set_ylabel("Test WER (%)")
    ax.set_title("Unseen Test Breakdown by Mode & Region")
    ax.legend(fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "02_baseline_vs_lora_overall_and_mode.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig3_speakers_and_outcomes(base_j: dict, lora_j: dict, compare_rows: list[dict]) -> tuple[Path, dict]:
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4), dpi=160)
    fig.suptitle(
        "Unseen-Speaker Generalization (All 10 Held-Out Val & Test Speakers) & 265 Test Sample Outcomes",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    def plot_spk(ax, split_key: str, title: str):
        bs = base_j["splits"][split_key]["by_speaker"]
        ls = lora_j["splits"][split_key]["by_speaker"]
        spks = sorted(bs.keys(), key=lambda s: bs[s]["wer_pct"])
        y = np.arange(len(spks))
        h = 0.36
        bv = [bs[s]["wer_pct"] for s in spks]
        lv = [ls[s]["wer_pct"] for s in spks]
        labels = [f"{s}\n(N={bs[s]['n']})" for s in spks]
        ax.barh(y - h / 2, bv, h, color="#94a3b8", label="Baseline WER")
        ax.barh(y + h / 2, lv, h, color="#0284c7", label="LoRA WER")
        for yi, (bval, lval) in enumerate(zip(bv, lv)):
            ax.text(bval + 0.35, yi - h / 2, f"{bval:.2f}%", va="center", fontsize=7.8)
            ax.text(lval + 0.35, yi + h / 2, f"{lval:.2f}%", va="center", fontsize=7.8, fontweight="bold", color="#0369a1")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.0)
        ax.set_xlim(0, max(bv) * 1.25)
        ax.set_xlabel("WER (%)")
        ax.set_title(title)
        ax.legend(fontsize=8.2, loc="lower right")
        ax.grid(axis="x", alpha=0.25)

    plot_spk(axes[0], "test", "5 Held-Out Test Speakers (Total N=265)")
    plot_spk(axes[1], "validation", "5 Held-Out Validation Speakers (Total N=255)")

    # Panel C: 265 Test sample outcome breakdown
    already_exact = 0
    fixed_to_exact = 0
    partial_improved = 0
    unchanged_err = 0
    regressed = 0
    for r in compare_rows:
        bw = float(r["baseline_wer"])
        lw = float(r["lora_wer"])
        if bw == 0.0 and lw == 0.0:
            already_exact += 1
        elif bw > 0.0 and lw == 0.0:
            fixed_to_exact += 1
        elif lw < bw:
            partial_improved += 1
        elif lw > bw:
            regressed += 1
        else:
            unchanged_err += 1

    outcomes = [
        ("Already Exact\n(0 -> 0 WER)", already_exact, "#94a3b8"),
        ("Fixed to 100% Exact\n(>0 -> 0 WER)", fixed_to_exact, "#16a34a"),
        ("Partially Improved\n(WER lowered)", partial_improved, "#0284c7"),
        ("Unchanged Error\n(same non-zero WER)", unchanged_err, "#f59e0b"),
        ("Regressed\n(LoRA WER higher)", regressed, "#ef4444"),
    ]
    ax = axes[2]
    olbl = [o[0] for o in outcomes]
    oval = [o[1] for o in outcomes]
    ocol = [o[2] for o in outcomes]
    yo = np.arange(len(outcomes))
    bars = ax.barh(yo, oval, color=ocol, edgecolor="#0f172a", linewidth=0.6)
    for b, v in zip(bars, oval):
        ax.text(v + 3, b.get_y() + b.get_height() / 2, f"{v} ({v/len(compare_rows)*100:.1f}%)", va="center", fontweight="bold", fontsize=8.5)
    ax.set_yticks(yo)
    ax.set_yticklabels(olbl, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, max(oval) * 1.32)
    ax.set_xlabel("Test Clip Count (Total=265)")
    ax.set_title("Per-Clip Outcome Transition (Baseline -> LoRA)")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "03_unseen_speaker_breakdown_and_errors.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    stats = {
        "already_exact": already_exact,
        "fixed_to_exact": fixed_to_exact,
        "partial_improved": partial_improved,
        "unchanged_err": unchanged_err,
        "regressed": regressed,
    }
    return out, stats


def make_fig4_4fold_cv(cv_j: dict, base_j: dict, lora_j: dict) -> Path:
    """Plot 4-Fold Speaker-Grouped CV WER/CER and Exact Match across 18 non-test speakers."""
    folds = cv_j["folds"]
    summary = cv_j["summary"]
    labels = [
        f"Fold {f['fold']}\n({f['val_clips']} clips / {f['val_speakers']} spk)"
        for f in folds
    ]
    wers = [f["wer_pct"] for f in folds]
    cers = [f["cer_pct"] for f in folds]
    ems = [f["exact_match_pct"] for f in folds]

    mean_wer = summary["mean_wer_pct"]
    std_wer = summary["std_wer_pct"]
    mean_em = summary["reported_mean_em_pct"]

    base_val_wer = base_j["splits"]["validation"]["vs_verified_gt"]["wer_pct"]
    base_test_wer = base_j["splits"]["test"]["vs_verified_gt"]["wer_pct"]
    lora_test_wer = lora_j["splits"]["test"]["vs_verified_gt"]["wer_pct"]
    lora_test_em = lora_j["splits"]["test"]["vs_verified_gt"]["exact_match_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=160)
    fig.suptitle(
        "4-Fold Speaker-Grouped Cross-Validation (18 Non-Test Speakers, 1,201 Clips — 0 Leakage)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(folds))
    w = 0.36
    b1 = ax1.bar(x - w / 2, wers, width=w, color="#2563eb", edgecolor="#0f172a", linewidth=0.6, label="Fold WER (%)")
    b2 = ax1.bar(x + w / 2, cers, width=w, color="#06b6d4", edgecolor="#0f172a", linewidth=0.6, label="Fold CER (%)")

    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=8.0, color="#0e7490")

    ax1.axhspan(max(0.0, mean_wer - std_wer), mean_wer + std_wer, color="#2563eb", alpha=0.12, label=f"CV Mean ± Std: {mean_wer:.2f}% ± {std_wer:.2f}%")
    ax1.axhline(mean_wer, color="#1d4ed8", linestyle="-", linewidth=1.6)
    ax1.axhline(base_val_wer, color="#94a3b8", linestyle="--", linewidth=1.3, label=f"Zero-Shot Val ({base_val_wer:.2f}%)")
    ax1.axhline(base_test_wer, color="#f97316", linestyle=":", linewidth=1.4, label=f"Zero-Shot Test ({base_test_wer:.2f}%)")
    ax1.axhline(lora_test_wer, color="#16a34a", linestyle="-.", linewidth=1.4, label=f"Held-Out LoRA Test ({lora_test_wer:.2f}%)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, max(base_val_wer + 2.2, 17.5))
    ax1.set_ylabel("Error Rate (%) — Lower is Better")
    ax1.set_title("Per-Fold Unseen-Speaker WER & CER vs Reference Baselines")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2)

    bars_em = ax2.bar(x, ems, width=0.52, color="#10b981", edgecolor="#0f172a", linewidth=0.6, label="Fold Exact Match (%)")
    for b in bars_em:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.1, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#065f46")

    ax2.axhline(mean_em, color="#047857", linestyle="-", linewidth=1.6, label=f"CV Mean EM: {mean_em:.1f}%")
    ax2.axhline(lora_test_em, color="#2563eb", linestyle="-.", linewidth=1.4, label=f"Held-Out LoRA Test EM ({lora_test_em:.1f}%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Exact Match Rate (%) — Higher is Better")
    ax2.set_title("Per-Fold Exact Sentence Match Rate (0-Error Utterances)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "04_4fold_speaker_grouped_cv.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    base_j = json.loads(BASE_JSON.read_text(encoding="utf-8"))
    lora_j = json.loads(LORA_JSON.read_text(encoding="utf-8"))
    compare_rows = list(csv.DictReader(COMPARE_CSV.open("r", encoding="utf-8")))

    f1 = make_fig1_optuna_and_curve(base_j["splits"]["validation"]["vs_verified_gt"]["wer_pct"])
    f2 = make_fig2_overall_and_mode(base_j, lora_j)
    f3, stats = make_fig3_speakers_and_outcomes(base_j, lora_j, compare_rows)
    figs = [f1, f2, f3]
    if CV_JSON.exists():
        cv_j = json.loads(CV_JSON.read_text(encoding="utf-8"))
        figs.append(make_fig4_4fold_cv(cv_j, base_j, lora_j))

    for p in figs:
        print(f"Saved: {p.relative_to(REPO)} ({p.stat().st_size / 1024:.1f} KB)")
    print("Test Outcome Stats (N=265):", stats)

    # Print verified top fixed & remaining error examples for documentation accuracy
    fixed = sorted(
        [r for r in compare_rows if float(r["lora_wer"]) == 0.0 and float(r["baseline_wer"]) > 0.0],
        key=lambda r: float(r["baseline_wer"]),
        reverse=True,
    )
    print("\nTop 6 Fixed-to-Exact Test Examples:")
    for r in fixed[:6]:
        print(f"  {r['sample_id']} ({r['region']}/{r['recording_mode']}): GT={r['transcript_final']!r} | BASE={r['baseline_pred']!r} (wer={r['baseline_wer']}) | LORA={r['lora_pred']!r}")

    errs = sorted(
        [r for r in compare_rows if float(r["lora_wer"]) > 0.0],
        key=lambda r: float(r["lora_wer"]),
        reverse=True,
    )
    print(f"\nRemaining Non-Zero LoRA Error Clips: {len(errs)} / {len(compare_rows)}")
    for r in errs[:5]:
        print(f"  {r['sample_id']} ({r['physical_speaker_id']}): GT={r['transcript_final']!r} | BASE={r['baseline_pred']!r} | LORA={r['lora_pred']!r} (wer={r['lora_wer']})")


if __name__ == "__main__":
    main()
