"""Generate v2 LoRA noise-augmented training & 4-condition benchmark figures.

Outputs under `docs/progress/audio_data_mining/figures/08_lora_v2_noise_results/`:
  1. `01_v2_stage2_training_curve.png` — Stage-2 Clean/Noisy/Composite Val WER convergence
  2. `02_base_vs_v1_vs_v2_4conditions.png` — Held-out Test WER & EM across 4 acoustic conditions

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/generate_lora_v2_viz.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
V2_JSON = REPO / "data" / "audio" / "artifacts" / "evaluation" / "phoasr_lora_v2_4cond_test_results.json"
FIG_DIR = REPO / "docs" / "progress" / "audio_data_mining" / "figures" / "08_lora_v2_noise_results"


def make_fig1_stage2_curve(data: dict) -> Path:
    """Plot Stage-2 Clean, Babble-10dB-2m, and Composite Validation WER across Epochs 1-12."""
    s2 = data["stage2_epochs"]
    epochs = [e["epoch"] for e in s2]
    clean = [e["clean_wer_pct"] for e in s2]
    noisy = [e["noisy_10dB_2m_wer_pct"] for e in s2]
    comp = [e["composite_wer_pct"] for e in s2]
    best = data["best_stage2_checkpoint"]
    stage1_best = data["stage1_tail_epochs"][-1]["composite_wer_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=160)
    fig.suptitle(
        "LoRA v2 Stage-2 Cosine Extension (Validation N=510: 255 Clean + 255 Babble 10 dB / 2 m)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    # Left: Composite & Clean Val WER
    ax1.plot(epochs, comp, marker="o", linewidth=2.2, color="#2563eb", label="Composite Val WER (0.5*Clean + 0.5*Noisy)")
    ax1.plot(epochs, clean, marker="s", linewidth=1.8, color="#10b981", label="Clean Val WER (N=255)")
    ax1.axhline(stage1_best, color="#64748b", linestyle="--", linewidth=1.3, label=f"Stage-1 Best Composite ({stage1_best:.2f}%)")
    ax1.scatter([best["epoch"]], [best["composite_wer_pct"]], s=150, marker="*", color="#f59e0b", edgecolor="#0f172a", zorder=6, label=f"Stage-2 Best Epoch 7 ({best['composite_wer_pct']:.2f}%)")
    ax1.annotate(
        f"Best Ep {int(best['epoch'])}\n{best['composite_wer_pct']:.2f}%",
        xy=(best["epoch"], best["composite_wer_pct"]),
        xytext=(best["epoch"] - 0.4, best["composite_wer_pct"] - 1.55),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#0f172a"},
        fontsize=8.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax1.set_xticks(epochs)
    ax1.set_ylim(1.5, 11.2)
    ax1.set_xlabel("Stage-2 Epoch (Early Stopping patience=5 at Ep 12)")
    ax1.set_ylabel("WER (%) — Lower is Better")
    ax1.set_title("Composite & Clean Validation WER Progression")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=8.2)

    # Right: Noisy Validation WER (babble_10dB_2m)
    s1_noisy = data["stage1_tail_epochs"][-1]["noisy_10dB_2m_wer_pct"]
    ax2.plot(epochs, noisy, marker="D", linewidth=2.2, color="#dc2626", label="Noisy Val WER (Babble 10 dB / 2 m)")
    ax2.axhline(s1_noisy, color="#64748b", linestyle="--", linewidth=1.3, label=f"Stage-1 Best Noisy ({s1_noisy:.2f}%)")
    ax2.scatter([best["epoch"]], [best["noisy_10dB_2m_wer_pct"]], s=150, marker="*", color="#f59e0b", edgecolor="#0f172a", zorder=6, label=f"Best Epoch 7 ({best['noisy_10dB_2m_wer_pct']:.2f}%)")
    for ep, val in zip(epochs, noisy):
        if ep in (1, 2, 4, 12):
            ax2.text(ep, val + 0.14, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#7f1d1d")
        elif ep == 7:
            ax2.text(ep, val - 0.18, f"{val:.2f}%", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#7f1d1d")
    ax2.set_xticks(epochs)
    ax2.set_ylim(12.8, 16.4)
    ax2.set_xlabel("Stage-2 Epoch (lr=1.5e-4 Cosine)")
    ax2.set_ylabel("Noisy Validation WER (%)")
    ax2.set_title("Noisy Validation (Babble 10 dB / 2 m) Progression")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "01_v2_stage2_training_curve.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig2_4cond_comparison(data: dict) -> Path:
    """Compare Base vs LoRA v1 vs LoRA v2 Final on 265 Test clips across 4 acoustic conditions."""
    cond_order = ["clean_1m", "babble_20dB_1m", "babble_10dB_2m", "babble_5dB_3m"]
    cond_labels = [
        "clean_1m\n(SNR Inf)",
        "babble_20dB_1m\n(SNR +20.0 dB)",
        "babble_10dB_2m\n(Eff +3.98 dB)",
        "babble_5dB_3m\n(Eff -4.54 dB)",
    ]
    conds = data["test_conditions"]

    base_wer = [conds[c]["base_wer_pct"] for c in cond_order]
    v1_wer = [conds[c]["v1_wer_pct"] for c in cond_order]
    v2_wer = [conds[c]["v2_final_wer_pct"] for c in cond_order]

    base_em = [conds[c]["base_em_pct"] for c in cond_order]
    v1_em = [conds[c]["v1_em_pct"] for c in cond_order]
    v2_em = [conds[c]["v2_final_em_pct"] for c in cond_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.5), dpi=160)
    fig.suptitle(
        "Held-Out Gold Test (N=265, 5 Unseen Speakers): Base PhoASR vs LoRA v1 vs LoRA v2 (Noise+Child Aug)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(cond_order))
    w = 0.26

    # Left: WER comparison
    b_b = ax1.bar(x - w, base_wer, width=w, color="#94a3b8", edgecolor="#0f172a", linewidth=0.5, label="Base PhoASR")
    b_1 = ax1.bar(x, v1_wer, width=w, color="#f97316", edgecolor="#0f172a", linewidth=0.5, label="LoRA v1 (Clean-only)")
    b_2 = ax1.bar(x + w, v2_wer, width=w, color="#2563eb", edgecolor="#0f172a", linewidth=0.5, label="LoRA v2 (Noise+Child Aug)")

    for bars, col in ((b_b, "#334155"), (b_1, "#9a3412"), (b_2, "#1e3a8a")):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%" if h >= 10 else f"{h:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_labels, fontsize=8.8)
    ax1.set_ylim(0, 142)
    ax1.set_ylabel("Word Error Rate (%) — Lower is Better")
    ax1.set_title("Test WER Across Clean -> Extreme Babble Conditions")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right: Exact Match comparison
    e_b = ax2.bar(x - w, base_em, width=w, color="#94a3b8", edgecolor="#0f172a", linewidth=0.5, label="Base PhoASR")
    e_1 = ax2.bar(x, v1_em, width=w, color="#f97316", edgecolor="#0f172a", linewidth=0.5, label="LoRA v1 (Clean-only)")
    e_2 = ax2.bar(x + w, v2_em, width=w, color="#10b981", edgecolor="#0f172a", linewidth=0.5, label="LoRA v2 (Noise+Child Aug)")

    for bars, col in ((e_b, "#334155"), (e_1, "#9a3412"), (e_2, "#065f46")):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cond_labels, fontsize=8.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Exact Match (%) — Higher is Better")
    ax2.set_title("Zero-Error Utterance Rate Across 4 Conditions")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "02_base_vs_v1_vs_v2_4conditions.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(V2_JSON.read_text(encoding="utf-8"))
    f1 = make_fig1_stage2_curve(data)
    f2 = make_fig2_4cond_comparison(data)
    for p in (f1, f2):
        print(f"Saved: {p.relative_to(REPO)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
