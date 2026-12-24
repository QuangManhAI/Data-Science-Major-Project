"""4-way NLU comparison plots: PhoASR+v2 vs Gipformer+v2 vs Gipformer+v3 vs Gipformer+v3.1.

Run: .venv/Scripts/python.exe scripts/asr/plot_phobert_v3_comparison.py
Out: docs/progress/audio_data_mining/figures/12_phobert_nlu_v3_gipformer/06_*.png, 07_*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path("docs/progress/audio_data_mining/figures/12_phobert_nlu_v3_gipformer")
OUT.mkdir(parents=True, exist_ok=True)

TIERS = ["gt_clean", "clean_1m", "babble_20dB_1m", "babble_10dB_2m", "babble_5dB_3m"]
# Held-out Gold Test N=265 intent accuracy (%), sources: 02_PHOBERT_NLU_V2_RESULTS.md,
# phobert_v3_gipformer/test_eval_v2_vs_v3.json, experiments/results/phobert_v3_1/test_eval_v2_vs_v3.json
SYSTEMS = {
    "PhoASR LoRA v2 + PhoBERT v2 (GPU)": ([99.25, 98.87, 98.49, 93.21, 36.23], "#718096"),
    "Gipformer INT8 + PhoBERT v2": ([99.25, 97.36, 97.36, 98.11, 44.53], "#DD6B20"),
    "Gipformer INT8 + PhoBERT v3 (thr 0.85)": ([98.11, 97.36, 97.36, 96.98, 45.66], "#90CDF4"),
    "Gipformer INT8 + PhoBERT v3.1 (thr 0.50)": ([98.87, 97.36, 97.74, 97.74, 46.04], "#2B6CB0"),
}

fig, ax = plt.subplots(figsize=(13, 5.2))
x = np.arange(len(TIERS))
w = 0.2
for i, (name, (vals, color)) in enumerate(SYSTEMS.items()):
    bars = ax.bar(x + (i - 1.5) * w, vals, w, label=name, color=color)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=7, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels(TIERS)
ax.set_ylim(0, 112)
ax.set_ylabel("Intent Accuracy (%)")
ax.set_title("Held-Out Gold Test (N=265, 5 unseen speakers): 4-way STT+NLU comparison")
ax.legend(fontsize=8.5, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "06_four_way_gold_test_comparison.png", dpi=180)
plt.close(fig)

# CV + OOD + footprint
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
names = ["PhoASR+v2", "Gip+v3", "Gip+v3.1"]
cols = ["#718096", "#90CDF4", "#2B6CB0"]
clean_m, clean_s = [99.33, 99.59, 99.58], [0.51, 0.63, 0.45]
noisy_m, noisy_s = [94.03, 99.10, 99.18], [2.57, 1.39, 1.23]
xi = np.arange(3)
axes[0].bar(xi - 0.18, clean_m, 0.36, yerr=clean_s, capsize=4, color=cols, edgecolor="black", label="Clean 1m")
axes[0].bar(xi + 0.18, noisy_m, 0.36, yerr=noisy_s, capsize=4, color=cols, hatch="//", edgecolor="black", label="Babble 10dB 2m")
axes[0].set_xticks(xi)
axes[0].set_xticklabels(names)
axes[0].set_ylim(88, 101.5)
axes[0].set_ylabel("Accuracy (%) mean ± std")
axes[0].set_title("5-Fold Speaker CV (18 speakers, 1,201 clips)")
axes[0].legend(fontsize=8)

ood = [52.38, 52.38, 71.43, 71.43]
axes[1].bar(["PhoASR+v2", "Gip+v2", "Gip+v3", "Gip+v3.1"], ood, color=["#718096", "#DD6B20", "#90CDF4", "#2B6CB0"])
for i, v in enumerate(ood):
    axes[1].text(i, v + 1, f"{v:.1f}%", ha="center")
axes[1].set_ylim(0, 85)
axes[1].set_title("Held-Out OOD 'unknown' rejection")
axes[1].set_ylabel("Recall (%)")

axes[2].bar(["PhoASR+v2\n(GPU)", "Gip INT8+v3.1\n(CPU ONNX INT8)"], [1020, 201.3], color=["#718096", "#2B6CB0"], label="Disk (MiB)")
axes[2].bar(["PhoASR+v2\n(GPU)", "Gip INT8+v3.1\n(CPU ONNX INT8)"], [1600, 0], color="none", edgecolor="#E53E3E", linewidth=2, hatch="xx", label="VRAM (MB)")
axes[2].set_title("Deployment footprint")
axes[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "07_cv_ood_footprint.png", dpi=180)
plt.close(fig)
print("Wrote", sorted(p.name for p in OUT.glob("0[67]_*.png")))
