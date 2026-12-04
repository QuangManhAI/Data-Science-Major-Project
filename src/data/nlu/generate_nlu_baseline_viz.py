"""Generate NLU EDA and 3-baseline comparison charts under docs/progress/nlu_finetune/figures/01_baselines/.

Outputs:
  1. `01_intent_distribution_gold_and_seed.png` — Intent counts across Gold Train/Val/Test vs seed.csv
  2. `02_nlu_baselines_across_asr_conditions.png` — Rule-Based vs TF-IDF+LogReg vs G19 PhoBERT across 5 tiers
  3. `03_per_intent_f1_noisy_comparison.png` — Per-intent F1 on Test `asr_babble_10dB_2m` across 3 baselines

Usage:
  .\\.venv\\Scripts\\python.exe src/data/nlu/generate_nlu_baseline_viz.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
METRICS_JSON = REPO / "data" / "audio" / "artifacts" / "evaluation" / "nlu_baselines_gold_v2_asr.json"
FIG_DIR = REPO / "docs" / "progress" / "nlu_finetune" / "figures" / "01_baselines"


def make_fig1_intent_distribution(data: dict) -> Path:
    counts = data["dataset_counts"]
    all_20 = sorted(set(counts["gold_train"]) | set(counts["seed_intents"]) | {"unknown"})

    tr = [counts["gold_train"].get(k, 0) for k in all_20]
    va = [counts["gold_validation"].get(k, 0) for k in all_20]
    te = [counts["gold_test"].get(k, 0) for k in all_20]
    sd = [counts["seed_intents"].get(k, 0) for k in all_20]

    # Sort by Gold Train descending
    order = np.argsort(tr)[::-1]
    labels = [all_20[i] for i in order]
    tr_s = [tr[i] for i in order]
    va_s = [va[i] for i in order]
    te_s = [te[i] for i in order]
    sd_s = [sd[i] for i in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "Hospital NLU Class Distribution: Real Gold Audio Splits (1,466 Clips, 19 Intents) vs Seed Templates",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    y = np.arange(len(labels))
    ax1.barh(y, tr_s, color="#2563eb", label="Gold Train (946 clips, 13 spk)")
    ax1.barh(y, va_s, left=tr_s, color="#f59e0b", label="Gold Val (255 clips, 5 spk)")
    left_te = np.array(tr_s) + np.array(va_s)
    ax1.barh(y, te_s, left=left_te, color="#10b981", label="Gold Test (265 clips, 5 spk)")
    totals = left_te + np.array(te_s)
    for yi, tot, tr_v in zip(y, totals, tr_s):
        note = f" {int(tot)} (tr={tr_v})" if tot > 0 else " 0 (OOD only)"
        ax1.text(tot + 2, yi, note, va="center", fontsize=8.0, fontweight="bold" if tr_v < 25 else "normal", color="#991b1b" if tr_v < 25 else "#0f172a")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(totals) * 1.24)
    ax1.set_xlabel("Utterance Count (1,466 Total Gold Clips)")
    ax1.set_title("Real Speaker-Disjoint Gold Splits (Imbalance: 15..164 in Train)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.4)

    ax2.barh(y, sd_s, color="#8b5cf6", edgecolor="#0f172a", linewidth=0.5)
    for yi, v in zip(y, sd_s):
        ax2.text(v + 0.25, yi, f"{v}", va="center", fontsize=8.4)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(sd_s) + 3.2)
    ax2.set_xlabel("Hand-Written Template Count (seed.csv Total = 100)")
    ax2.set_title("Template Coverage in data/nlu/seed.csv (Incl. unknown=5)")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "01_intent_distribution_gold_and_seed.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig2_baselines_across_tiers(data: dict) -> Path:
    tiers = ["gt_clean", "asr_clean_1m", "asr_babble_20dB_1m", "asr_babble_10dB_2m", "asr_babble_5dB_3m"]
    tier_labels = [
        "GT Clean\n(WER 0%)",
        "v2 ASR Clean\n(WER 1.87%)",
        "v2 ASR 20dB 1m\n(WER 2.28%)",
        "v2 ASR 10dB 2m\n(WER 11.05%)",
        "v2 ASR 5dB 3m\n(WER 86.85%)",
    ]
    models = [
        ("rule", "Rule-Based (G14)", "#2563eb"),
        ("tfidf_logreg", "TF-IDF + LogReg (Train+Seed)", "#f97316"),
        ("phobert_g19", "G19 PhoBERT (Unseg. Windows)", "#dc2626"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.5), dpi=160)
    fig.suptitle(
        "Held-Out Gold Test (N=265) NLU Baselines Across GT & LoRA v2 ASR Acoustic Conditions",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(tiers))
    w = 0.25

    for idx, (m_key, m_lbl, col) in enumerate(models):
        offset = (idx - 1) * w
        accs = [data["baselines"][m_key]["test"][t]["accuracy_pct"] for t in tiers]
        f1s = [data["baselines"][m_key]["test"][t]["macro_f1_19_pct"] for t in tiers]

        b1 = ax1.bar(x + offset, accs, width=w, color=col, edgecolor="#0f172a", linewidth=0.5, label=m_lbl)
        b2 = ax2.bar(x + offset, f1s, width=w, color=col, edgecolor="#0f172a", linewidth=0.5, label=m_lbl)
        for b in b1:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        for b in b2:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    for ax, title, ylab in (
        (ax1, "Intent Accuracy (%) Across ASR Tiers", "Accuracy (%)"),
        (ax2, "19-Intent Macro-F1 (%) Across ASR Tiers", "Macro-F1 (%)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(tier_labels, fontsize=8.4)
        ax.set_ylim(0, 118)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, fontsize=8.8)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out = FIG_DIR / "02_nlu_baselines_across_asr_conditions.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig3_per_intent_noisy_f1(data: dict) -> Path:
    r_f1 = data["baselines"]["rule"]["test"]["asr_babble_10dB_2m"]["per_intent_f1_pct"]
    t_f1 = data["baselines"]["tfidf_logreg"]["test"]["asr_babble_10dB_2m"]["per_intent_f1_pct"]
    g_f1 = data["baselines"]["phobert_g19"]["test"]["asr_babble_10dB_2m"]["per_intent_f1_pct"]

    intents = sorted(r_f1.keys(), key=lambda k: min(r_f1[k], t_f1[k]))
    y = np.arange(len(intents))
    h = 0.27

    fig, ax = plt.subplots(figsize=(13.5, 8.2), dpi=160)
    ax.barh(y - h, [r_f1[k] for k in intents], height=h, color="#2563eb", label=f"Rule-Based (Macro {data['baselines']['rule']['test']['asr_babble_10dB_2m']['macro_f1_19_pct']:.1f}%)")
    ax.barh(y, [t_f1[k] for k in intents], height=h, color="#f97316", label=f"TF-IDF + LogReg (Macro {data['baselines']['tfidf_logreg']['test']['asr_babble_10dB_2m']['macro_f1_19_pct']:.1f}%)")
    ax.barh(y + h, [g_f1[k] for k in intents], height=h, color="#dc2626", label=f"G19 PhoBERT Unseg (Macro {data['baselines']['phobert_g19']['test']['asr_babble_10dB_2m']['macro_f1_19_pct']:.1f}%)")

    ax.set_yticks(y)
    ax.set_yticklabels(intents, fontsize=9.0)
    ax.set_xlim(0, 108)
    ax.set_xlabel("F1 Score (%) on v2 ASR babble_10dB_2m (Gold Test N=265)")
    ax.set_title("Per-Intent Baseline F1 Under Noisy Hospital ASR (babble_10dB_2m, WER 11.05%)", fontweight="bold", pad=28)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=8.8)

    fig.tight_layout()
    out = FIG_DIR / "03_per_intent_f1_noisy_comparison.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    for fn in (make_fig1_intent_distribution, make_fig2_baselines_across_tiers, make_fig3_per_intent_noisy_f1):
        p = fn(data)
        print(f"Saved: {p.relative_to(REPO)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
