"""Generate publication-quality charts for the PhoBERT fine-tuning report."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

ART_DIR = Path("/Users/quangmanh/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f")
REPO = Path("/Users/quangmanh/Project/Data-Science-Major-Project")
CMP_CSV = ART_DIR / "scratch" / "stt_bert_eval" / "compare_full.csv"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
})

# ==============================================================================
# Chart 1: Training Curves (v1 vs v2 Loss, Val Macro-F1, and LR Schedule)
# ==============================================================================
epochs = np.arange(1, 11)
v1_tr = [2.7394, 1.2283, 0.3604, 0.1363, 0.0797, 0.0542, 0.0419, 0.0354, 0.0316, 0.0298]
v1_va = [1.9032, 0.5022, 0.1444, 0.0699, 0.0448, 0.0331, 0.0267, 0.0231, 0.0211, 0.0205]
v1_f1 = [0.9392, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000]

v2_tr = [2.7842, 1.3177, 0.3933, 0.1435, 0.0800, 0.0553, 0.0429, 0.0360, 0.0323, 0.0301]
v2_va = [2.0205, 0.5633, 0.1538, 0.0731, 0.0460, 0.0337, 0.0271, 0.0233, 0.0213, 0.0207]
v2_f1 = [0.9189, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000]

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

# Panel A: Loss curves (linear)
ax = axes[0]
ax.plot(epochs, v2_tr, "-o", color="#1D4ED8", lw=2.2, ms=5, label="v2 Train Loss (14/11)")
ax.plot(epochs, v2_va, "-s", color="#DC2626", lw=2.2, ms=5, label="v2 Val Loss (14/11)")
ax.plot(epochs, v1_tr, "--", color="#93C5FD", lw=1.6, label="v1 Train Loss (22/10)")
ax.plot(epochs, v1_va, "--", color="#FCA5A5", lw=1.6, label="v1 Val Loss (22/10)")
ax.annotate("Best ckpt: ep 10\nval_loss = 0.0207", xy=(10, 0.0207), xytext=(5.6, 0.72),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
            fontsize=8.5, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FECACA"))
ax.set(title="A. Train & Validation Loss (Cross-Entropy)", xlabel="Epoch", ylabel="Loss", xticks=epochs)
ax.grid(True, alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# Panel B: Log-scale Val Loss + Val Macro-F1
ax = axes[1]
ax.plot(epochs, v2_f1, "-o", color="#059669", lw=2.4, ms=6, label="v2 Val Macro-F1")
ax.plot(epochs, v1_f1, "--^", color="#6EE7B7", lw=1.6, ms=5, label="v1 Val Macro-F1")
ax.set_ylim(0.88, 1.02)
ax.set(title="B. Val Macro-F1 (bão hòa từ Epoch 2)", xlabel="Epoch", ylabel="Macro-F1", xticks=epochs)
ax.annotate("Val F1 đạt 1.0000 từ ep 2\n→ chọn ckpt theo val_loss nhỏ nhất",
            xy=(2, 1.0), xytext=(3.1, 0.935),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
            fontsize=8.5, color="#065F46",
            bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#A7F3D0"))
ax.grid(True, alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8, loc="lower right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# Panel C: LR schedule
ax = axes[2]
steps_per_ep = 166
total_steps = steps_per_ep * 10
warmup = int(0.1 * total_steps)
st = np.arange(total_steps + 1)
lr = np.where(st <= warmup, 2e-5 * (st / warmup), 2e-5 * np.maximum(0.0, (total_steps - st) / (total_steps - warmup)))
ax.plot(st / steps_per_ep, lr * 1e5, color="#7C3AED", lw=2.3)
ax.fill_between(st / steps_per_ep, 0, lr * 1e5, color="#EDE9FE", alpha=0.7)
ax.axvline(1.0, color="#6D28D9", ls=":", lw=1.2)
ax.annotate("Warmup 10%\n(166 steps)\npeak 2.0e-5", xy=(1.0, 2.0), xytext=(2.6, 1.72),
            arrowprops=dict(arrowstyle="->", color="#6D28D9", lw=1.2),
            fontsize=8.5, color="#5B21B6")
ax.set(title="C. Lịch Learning Rate (AdamW Linear)", xlabel="Epoch (166 steps/epoch)", ylabel=r"Learning Rate ($\times 10^{-5}$)", xticks=epochs)
ax.grid(True, alpha=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

fig.suptitle("Quá trình Fine-tune PhoBERT-base-v2 (20 Intent Bệnh Viện, Apple M4 MPS)", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(ART_DIR / "chart_01_training_curves.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Chart 2: Dataset Composition (data/nlu/train.csv by source)
# ==============================================================================
train_df = pd.read_csv(REPO / "data" / "nlu" / "train.csv")
print("Train sources:", train_df["source"].value_counts().to_dict())
piv = train_df.pivot_table(index="intent", columns="source", values="id", aggfunc="count", fill_value=0)
piv = piv.loc[piv.sum(axis=1).sort_values(ascending=True).index]

src_colors = {
    "seed": "#1D4ED8",
    "template": "#0EA5E9",
    "variant": "#10B981",
    "asr_noise": "#F59E0B",
    "nonsense": "#8B5CF6",
    "reviewed": "#EC4899",
}
cols_order = [c for c in ["seed", "template", "variant", "reviewed", "nonsense", "asr_noise"] if c in piv.columns]

fig, ax = plt.subplots(figsize=(11, 6.4), dpi=160)
left = np.zeros(len(piv))
for c in cols_order:
    vals = piv[c].to_numpy()
    ax.barh(piv.index, vals, left=left, label=f"{c} ({int(vals.sum())})", color=src_colors.get(c, "#6B7280"), height=0.72)
    left += vals
for i, tot in enumerate(left):
    ax.text(tot + 1.5, i, f"{int(tot)}", va="center", fontsize=8, color="#374151", fontweight="bold")
ax.set(title=f"Cơ cấu tập Train PhoBERT theo 20 Intent & Nguồn dữ liệu (Tổng = {len(train_df):,} câu; Val = 360 câu)",
       xlabel="Số lượng câu huấn luyện", ylabel="")
ax.set_xlim(0, left.max() + 18)
ax.grid(axis="x", alpha=0.6)
ax.legend(title="Nguồn dữ liệu", frameon=True, facecolor="white", edgecolor="#E5E7EB", loc="lower right", fontsize=8.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(ART_DIR / "chart_02_dataset_composition.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Chart 3: End-to-End Evolution & Performance vs SNR
# ==============================================================================
df = pd.read_csv(CMP_CSV)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), dpi=160)

# Panel A: Pipeline progression bar chart
ax = axes[0]
pipelines = [
    "PhoBERT v1\n+ STT cũ\n(22/10)",
    "PhoBERT v2\n+ STT cũ\n(14/11)",
    "Luật G14\n+ STT mới\n(PhoASR-FT)",
    "PhoBERT v2\n+ STT mới\n(PhoASR-FT)",
]
accs = [83.8, 88.6, 96.8, 97.4]
f1s = [88.0, 90.6, 97.2, 97.7]
recalls = [77.8, 79.2, 97.2, 97.2]

x = np.arange(len(pipelines))
w = 0.25
b1 = ax.bar(x - w, accs, w, label="Accuracy (%)", color="#2563EB")
b2 = ax.bar(x, f1s, w, label="Macro-F1 (%)", color="#10B981")
b3 = ax.bar(x + w, recalls, w, label="Recall cap_cuu (%)", color="#F59E0B")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax.set_ylim(68, 104)
ax.set_xticks(x)
ax.set_xticklabels(pipelines, fontsize=8.5)
ax.set(title="A. Tiến hóa hiệu năng trên 1,440 mẫu test_stt", ylabel="Điểm (%)")
ax.grid(axis="y", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.5, loc="lower right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# Panel B: Macro-F1 vs SNR
ax = axes[1]
snr_order = ["sạch", "30 dB", "20 dB", "10 dB", "5 dB"]
snr_key = np.where(df["noise"] == "none", "sạch", df["snr_db"].map(lambda v: f"{v:g} dB"))

def grp_f1(col):
    out = []
    for k in snr_order:
        g = df[snr_key == k]
        out.append(f1_score(g["intent"], g[col], average="macro", labels=sorted(set(g["intent"])), zero_division=0) * 100)
    return out

y_old_bert = grp_f1("old_bert_pred")
y_new_bert = grp_f1("new_bert_pred")
y_old_rule = grp_f1("old_rule_pred")
y_new_rule = grp_f1("new_rule_pred")

xs = np.arange(len(snr_order))
ax.plot(xs, y_new_bert, "-o", color="#DC2626", lw=2.6, ms=7, label="STT mới + PhoBERT v2")
ax.plot(xs, y_new_rule, "--s", color="#F59E0B", lw=1.9, ms=5.5, label="STT mới + Luật G14")
ax.plot(xs, y_old_bert, "-^", color="#2563EB", lw=2.0, ms=6, label="STT cũ + PhoBERT v2")
ax.plot(xs, y_old_rule, ":d", color="#9CA3AF", lw=1.6, ms=5, label="STT cũ + Luật G14")

for xi, (yo, yn) in enumerate(zip(y_old_bert, y_new_bert)):
    ax.text(xi, yn + 0.9, f"{yn:.1f}%", ha="center", fontsize=8, color="#B91C1C", fontweight="bold")
    if xi >= 3:
        ax.text(xi, yo - 2.3, f"{yo:.1f}%", ha="center", fontsize=8, color="#1D4ED8")

ax.annotate("+17.6% F1\nở 5 dB!", xy=(4, y_new_bert[4]), xytext=(2.15, 80.5),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
            fontsize=8.5, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FECACA"))
ax.set_ylim(68, 104)
ax.set_xticks(xs)
ax.set_xticklabels(snr_order, fontsize=9)
ax.set(title="B. Macro-F1 theo mức nhiễu SNR (babble + white)", xlabel="Mức nhiễu âm thanh", ylabel="Macro-F1 (%)")
ax.grid(True, alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.2, loc="lower left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

fig.suptitle("Hiệu năng đầu-cuối: Ảnh hưởng của PhoBERT v2 & STT mới (PhoASR-whisper-small-hospital-vi)", fontsize=12.5, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(ART_DIR / "chart_03_pipeline_evolution_snr.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Chart 4: Per-Class F1 Dumbbell Chart (STT cũ+BERT vs STT mới+BERT)
# ==============================================================================
labels = sorted(set(df["intent"]))
f1_old = f1_score(df["intent"], df["old_bert_pred"], average=None, labels=labels, zero_division=0)
f1_new = f1_score(df["intent"], df["new_bert_pred"], average=None, labels=labels, zero_division=0)
order = np.argsort(f1_new - f1_old)

fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=160)
y_pos = np.arange(len(labels))
for idx, i in enumerate(order):
    fo, fn = f1_old[i], f1_new[i]
    ax.plot([fo, fn], [idx, idx], color="#93C5FD", lw=3.0, zorder=1)
    ax.scatter(fo, idx, color="#2563EB", s=55, zorder=2, label="STT cũ + PhoBERT v2" if idx == 0 else "")
    ax.scatter(fn, idx, color="#DC2626", s=65, zorder=3, label="STT mới + PhoBERT v2" if idx == 0 else "")
    ax.text(fn + 0.005, idx, f"{fn:.3f} ({fn - fo:+.3f})", va="center", fontsize=8, color="#111827", fontweight="bold")

ax.set_yticks(y_pos)
ax.set_yticklabels([labels[i] for i in order], fontsize=9)
ax.set_xlim(0.78, 1.075)
ax.set(title="F1 từng lớp Intent trên 1,440 mẫu test_stt: STT cũ+PhoBERT vs STT mới+PhoBERT",
       xlabel="F1 Score")
ax.grid(axis="x", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", loc="lower left", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(ART_DIR / "chart_04_per_class_f1.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("Saved all 4 charts to", ART_DIR)
