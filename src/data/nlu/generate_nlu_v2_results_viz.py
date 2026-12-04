"""Generate PhoBERT NLU v2 Optuna, 4-Model Held-Out Test, and 5-Fold Speaker CV visualizations.

Outputs under `docs/progress/nlu_finetune/figures/02_v2_results/`:
  1. `01_optuna_10trials_and_batch_effect.png` — 10 Optuna trials (Composite Val Macro-F1 by batch size)
  2. `02_all_models_test_5tiers.png` — Held-out Gold Test (N=265) 4-model comparison across 5 ASR tiers
  3. `03_5fold_speaker_grouped_nlu_cv.png` — 5-Fold Speaker-Grouped CV across 18 unseen speakers

Usage:
  .\\.venv\\Scripts\\python.exe src/data/nlu/generate_nlu_v2_results_viz.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
EVAL_DIR = REPO / "data" / "audio" / "artifacts" / "evaluation"
BASE_JSON = EVAL_DIR / "nlu_baselines_gold_v2_asr.json"
OPTUNA_JSON = EVAL_DIR / "phobert_nlu_v2_optuna_trials.json"
V2_JSON = EVAL_DIR / "phobert_nlu_v2_results_and_cv.json"
FIG_DIR = REPO / "docs" / "progress" / "nlu_finetune" / "figures" / "02_v2_results"


def make_fig1_optuna(trials: list[dict]) -> Path:
    sorted_t = sorted(trials, key=lambda t: t["composite_f1"], reverse=True)
    labels = [f"Trial #{t['number']} (lr={t['params']['learning_rate']:.1e}, bs={t['params']['batch_size']})" for t in sorted_t]
    vals = [t["composite_f1"] * 100.0 for t in sorted_t]
    colors = ["#2563eb" if t["params"]["batch_size"] == 16 else "#94a3b8" for t in sorted_t]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.4), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "PhoBERT NLU v2 Optuna HPO (10 Trials — Composite Val Macro-F1: 0.5*Clean + 0.5*Babble 10dB)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    y = np.arange(len(sorted_t))
    bars = ax1.barh(y, vals, color=colors, edgecolor="#0f172a", linewidth=0.6)
    bars[0].set_color("#10b981")
    for b, v in zip(bars, vals):
        ax1.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(80, 99.5)
    ax1.set_xlabel("Composite Validation Macro-F1 (%)")
    ax1.set_title("Ranked Optuna Trials (Green = Best Trial #9, Blue = bs=16, Gray = bs=32)")
    ax1.grid(axis="x", alpha=0.25)

    # Right: LR vs Composite F1 scatter colored by batch_size
    lrs_16 = [t["params"]["learning_rate"] * 1e5 for t in trials if t["params"]["batch_size"] == 16]
    f1s_16 = [t["composite_f1"] * 100.0 for t in trials if t["params"]["batch_size"] == 16]
    lrs_32 = [t["params"]["learning_rate"] * 1e5 for t in trials if t["params"]["batch_size"] == 32]
    f1s_32 = [t["composite_f1"] * 100.0 for t in trials if t["params"]["batch_size"] == 32]

    ax2.scatter(lrs_16, f1s_16, s=95, color="#2563eb", edgecolor="#0f172a", zorder=4, label="batch_size = 16 (Top 4 trials)")
    ax2.scatter(lrs_32, f1s_32, s=85, color="#94a3b8", marker="s", edgecolor="#0f172a", zorder=3, label="batch_size = 32")
    best_t = sorted_t[0]
    ax2.scatter([best_t["params"]["learning_rate"] * 1e5], [best_t["composite_f1"] * 100.0], s=180, marker="*", color="#f59e0b", edgecolor="#0f172a", zorder=5, label=f"Best Trial #9 ({best_t['composite_f1']*100:.2f}%)")
    ax2.set_xlabel("Learning Rate (x 1e-5)")
    ax2.set_ylabel("Composite Val Macro-F1 (%)")
    ax2.set_ylim(82.5, 98.5)
    ax2.set_title("Learning Rate & Batch Size Sensitivity")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.4)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "01_optuna_10trials_and_batch_effect.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig2_all_models(base: dict, v2: dict) -> Path:
    tiers = ["gt_clean", "asr_clean_1m", "asr_babble_20dB_1m", "asr_babble_10dB_2m", "asr_babble_5dB_3m"]
    tier_labels = [
        "GT Clean\n(WER 0%)",
        "v2 ASR Clean\n(WER 1.87%)",
        "v2 ASR 20dB 1m\n(WER 2.28%)",
        "v2 ASR 10dB 2m\n(WER 11.05%)",
        "v2 ASR 5dB 3m\n(WER 86.85%)",
    ]

    series = [
        ("Rule-Based (G14)", [base["baselines"]["rule"]["test"][t]["accuracy_pct"] for t in tiers], [base["baselines"]["rule"]["test"][t]["macro_f1_19_pct"] for t in tiers], "#64748b"),
        ("G19 PhoBERT (Old)", [base["baselines"]["phobert_g19"]["test"][t]["accuracy_pct"] for t in tiers], [base["baselines"]["phobert_g19"]["test"][t]["macro_f1_19_pct"] for t in tiers], "#dc2626"),
        ("TF-IDF + LogReg", [base["baselines"]["tfidf_logreg"]["test"][t]["accuracy_pct"] for t in tiers], [base["baselines"]["tfidf_logreg"]["test"][t]["macro_f1_19_pct"] for t in tiers], "#f97316"),
        ("PhoBERT NLU v2 (Ours)", [v2["test_5_tiers"][t]["accuracy_pct"] for t in tiers], [v2["test_5_tiers"][t]["macro_f1_19_pct"] for t in tiers], "#10b981"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8), dpi=160)
    fig.suptitle(
        "Held-Out Gold Test (N=265, 5 Unseen Speakers): All 3 Baselines vs PhoBERT NLU v2",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(tiers))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (name, accs, f1s, col), off in zip(series, offsets):
        b1 = ax1.bar(x + off, accs, width=w, color=col, edgecolor="#0f172a", linewidth=0.45, label=name)
        b2 = ax2.bar(x + off, f1s, width=w, color=col, edgecolor="#0f172a", linewidth=0.45, label=name)
        for b in b1:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold" if name.startswith("PhoBERT NLU v2") else "normal")
        for b in b2:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold" if name.startswith("PhoBERT NLU v2") else "normal")

    for ax, title, ylab in (
        (ax1, "Intent Accuracy (%) Across 5 Acoustic Tiers", "Accuracy (%)"),
        (ax2, "19-Intent Macro-F1 (%) Across 5 Acoustic Tiers", "Macro-F1 (%)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(tier_labels, fontsize=8.4)
        ax.set_ylim(0, 114)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=4, fontsize=8.8)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out = FIG_DIR / "02_all_models_test_5tiers.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig3_5fold_cv(v2: dict) -> Path:
    cv = v2["cv_5fold_speaker_grouped"]
    folds = cv["folds"]
    labels = [f"Fold {f['fold']}\n({f['val_clips']} clips / {len(f['val_speakers'])} spk)" for f in folds]

    c_acc = [f["clean_acc_pct"] for f in folds]
    n_acc = [f["noisy_acc_pct"] for f in folds]
    c_f1 = [f["clean_f1_pct"] for f in folds]
    n_f1 = [f["noisy_f1_pct"] for f in folds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=160)
    fig.suptitle(
        "5-Fold Speaker-Grouped NLU Cross-Validation (18 Unseen Speakers, 1,201 Clips — 0 Leakage)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(folds))
    w = 0.35

    # Left: Accuracy Clean vs Noisy
    b1 = ax1.bar(x - w / 2, c_acc, width=w, color="#10b981", edgecolor="#0f172a", linewidth=0.5, label="Clean ASR Accuracy (%)")
    b2 = ax1.bar(x + w / 2, n_acc, width=w, color="#2563eb", edgecolor="#0f172a", linewidth=0.5, label="Babble 10dB/2m ASR Accuracy (%)")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")
    ax1.axhline(cv["mean_clean_acc_pct"], color="#047857", linestyle="--", linewidth=1.3, label=f"Mean Clean Acc: {cv['mean_clean_acc_pct']:.2f}% ± {cv['std_clean_acc_pct']:.2f}%")
    ax1.axhline(cv["mean_noisy_acc_pct"], color="#1d4ed8", linestyle=":", linewidth=1.5, label=f"Mean Noisy Acc: {cv['mean_noisy_acc_pct']:.2f}% ± {cv['std_noisy_acc_pct']:.2f}%")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(75, 108)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Per-Fold Unseen-Speaker Intent Accuracy")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Right: Macro-F1 Clean vs Noisy
    f_b1 = ax2.bar(x - w / 2, c_f1, width=w, color="#10b981", edgecolor="#0f172a", linewidth=0.5, label="Clean ASR Macro-F1 (%)")
    f_b2 = ax2.bar(x + w / 2, n_f1, width=w, color="#06b6d4", edgecolor="#0f172a", linewidth=0.5, label="Babble 10dB/2m ASR Macro-F1 (%)")
    for b in f_b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")
    for b in f_b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0e7490")
    ax2.axhline(cv["mean_clean_f1_pct"], color="#047857", linestyle="--", linewidth=1.3, label=f"Mean Clean F1: {cv['mean_clean_f1_pct']:.2f}% ± {cv['std_clean_f1_pct']:.2f}%")
    ax2.axhline(cv["mean_noisy_f1_pct"], color="#0e7490", linestyle=":", linewidth=1.5, label=f"Mean Noisy F1: {cv['mean_noisy_f1_pct']:.2f}% ± {cv['std_noisy_f1_pct']:.2f}%")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylim(75, 108)
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_title("Per-Fold Unseen-Speaker Macro-F1")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "03_5fold_speaker_grouped_nlu_cv.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    trials = json.loads(OPTUNA_JSON.read_text(encoding="utf-8"))
    base = json.loads(BASE_JSON.read_text(encoding="utf-8"))
    v2 = json.loads(V2_JSON.read_text(encoding="utf-8"))

    for p in (make_fig1_optuna(trials), make_fig2_all_models(base, v2), make_fig3_5fold_cv(v2)):
        print(f"Saved: {p.relative_to(REPO)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
