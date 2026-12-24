"""Generate 5 comparison plots: Gipformer (`Base`, `v3`, `Hospital-v2 CPU & GPU`) vs. `PhoASR LoRA v2`.

Reads verified experiment JSON artifacts and writes 300-DPI PNG charts to:
  docs/progress/audio_data_mining/figures/10_gipformer_vs_phoasr/

Usage:
  .\\.venv\\Scripts\\python.exe scripts/asr/plot_gipformer_vs_phoasr.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO / "experiments" / "results"
OUT_DIR = REPO / "docs" / "progress" / "audio_data_mining" / "figures" / "10_gipformer_vs_phoasr"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

COLORS = {
    "phoasr_v2": "#1F77B4",
    "gip15_base": "#7F8C8D",
    "gipv3_hw": "#9B59B6",
    "gipv2_fp32": "#16A085",
    "gipv2_int8": "#E67E22",
    "gipv2_gpu": "#C0392B",
    "gipv2_int8_gpu": "#8E44AD",
}


def load_json(name: str) -> dict | list:
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, filename: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)
    return out


def plot_01_training_curve(history: list[dict], stage_a: dict, stage_b: dict) -> None:
    epochs = [h["epoch"] for h in history]
    loss = [h["train_loss"] for h in history]
    val_clean = [h["val_clean"] for h in history]
    val_noisy = [h["val_noisy"] for h in history]
    val_comp = [h["val_composite"] for h in history]

    pho_val_clean = stage_a["models"]["phoasr_lora_v2_merged"]["validation"]["clean_1m"]["wer_pct"]
    pho_val_noisy = stage_a["models"]["phoasr_lora_v2_merged"]["validation"]["babble_10dB_2m"]["wer_pct"]
    pho_val_comp = stage_a["models"]["phoasr_lora_v2_merged"]["composite_val_wer_pct"]
    base_comp = stage_a["models"]["gipformer15_base_fp32"]["composite_val_wer_pct"]
    onnx_comp = stage_b["models"]["gipformer15_hospital_v2_fp32_plain"]["composite_val_wer_pct"]

    best_idx = int(np.argmin(val_comp))
    best_ep = epochs[best_idx]
    best_val = val_comp[best_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    fig.suptitle(
        "Giai đoạn B: Đường cong Huấn luyện Gipformer-1.5-Hospital v2 vs. Mốc Validation PhoASR",
        fontsize=13,
        fontweight="bold",
    )

    # Left: Train loss + Val Clean vs PhoASR
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l1 = ax1.plot(epochs, loss, color="#34495E", marker="o", markersize=4, lw=2.0, label="Train Pruned RNN-T Loss (trái)")
    l2 = ax1_r.plot(epochs, val_clean, color=COLORS["gipv2_fp32"], marker="s", markersize=4.5, lw=2.2, label="Gipformer-v2 Val Clean WER % (phải)")
    l3 = ax1_r.axhline(pho_val_clean, color=COLORS["phoasr_v2"], ls="--", lw=1.8, label=f"PhoASR LoRA v2 Val Clean ({pho_val_clean:.2f}%)")
    l4 = ax1_r.axhline(5.23, color="#5DADE2", ls=":", lw=1.6, label="PhoASR LoRA v1 Val Clean (5.23% [Ref 07])")

    ax1.set_title("Hội tụ Train Loss & Val Clean WER (%)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("RNN-T Loss", color="#34495E")
    ax1_r.set_ylabel("Validation Clean WER (%)", color=COLORS["gipv2_fp32"])
    ax1.set_xticks(range(2, 21, 2))
    ax1_r.set_ylim(0, 7.5)
    lines = l1 + l2 + [l3, l4]
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.3, framealpha=0.92)

    # Right: Val 10dB + Composite vs PhoASR v2 & Base
    ax2.plot(epochs, val_noisy, color=COLORS["gipv2_int8"], marker="^", markersize=4.5, lw=2.0, label="Gipformer-v2 Val Babble 10dB-2m")
    ax2.plot(epochs, val_comp, color=COLORS["gipv2_fp32"], marker="o", markersize=5, lw=2.4, label="Gipformer-v2 Composite Val (50/50)")
    ax2.axhline(base_comp, color=COLORS["gip15_base"], ls="-.", lw=1.6, label=f"Gipformer-1.5 Base Composite ({base_comp:.2f}%)")
    ax2.axhline(pho_val_noisy, color="#5499C7", ls=":", lw=1.7, label=f"PhoASR LoRA v2 Val 10dB ({pho_val_noisy:.2f}%)")
    ax2.axhline(pho_val_comp, color=COLORS["phoasr_v2"], ls="--", lw=1.9, label=f"PhoASR LoRA v2 Composite ({pho_val_comp:.2f}%)")

    ax2.scatter([best_ep], [best_val], color="#C0392B", s=110, zorder=6)
    ax2.annotate(
        f"Best Ep {best_ep}: {best_val:.2f}%\n(ONNX FP32: {onnx_comp:.2f}%)",
        xy=(best_ep, best_val),
        xytext=(best_ep - 8.2, 1.3),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.3),
        fontsize=8.6,
        fontweight="bold",
        color="#922B21",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec="#C0392B", alpha=0.95),
    )

    ax2.set_title("Validation Nhiễu 10dB & Composite WER (Giảm 4.9x so Base)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation WER (%)")
    ax2.set_xticks(range(2, 21, 2))
    ax2.set_ylim(0, 24.5)
    ax2.legend(loc="upper right", fontsize=8.1, framealpha=0.92)

    save_fig(fig, "01_stage_b_training_curve.png")


def plot_02_4cond_wer_and_em(stage_a: dict, stage_b: dict) -> None:
    conds = ["clean_1m", "babble_20dB_1m", "babble_10dB_2m", "babble_5dB_3m"]
    cond_labels = ["Clean\n(1 m)", "Babble 20dB\n(1 m)", "Babble 10dB\n(2 m)", "Babble 5dB\n(3 m)"]
    series = [
        ("PhoASR LoRA v2 (GPU)", stage_a["models"]["phoasr_lora_v2_merged"]["test"], COLORS["phoasr_v2"]),
        ("Gipformer-1.5 Base", stage_a["models"]["gipformer15_base_fp32"]["test"], COLORS["gip15_base"]),
        ("Gipformer-v3 + HW", stage_a["models"]["gipformer_v3_zac2026_hotwords"]["test"], COLORS["gipv3_hw"]),
        ("Gipformer-v2 FP32 (Mới)", stage_b["models"]["gipformer15_hospital_v2_fp32_plain"]["test"], COLORS["gipv2_fp32"]),
        ("Gipformer-v2 INT8 (Mới)", stage_b["models"]["gipformer15_hospital_v2_int8_plain"]["test"], COLORS["gipv2_int8"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), constrained_layout=True)
    fig.suptitle(
        "So sánh Độ chính xác Test 4 Điều kiện (N=265 x 4): PhoASR LoRA v2 vs. Các phiên bản Gipformer",
        fontsize=13,
        fontweight="bold",
    )

    x = np.arange(len(conds))
    w = 0.165
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w

    for metric, ax, title, ylabel, ylim in [
        ("wer_pct", ax1, "Word Error Rate — WER (%)  [Thấp hơn là tốt hơn]", "WER (%)", (0, 104)),
        ("exact_match_pct", ax2, "Tỷ lệ Khớp Tuyệt đối — Exact Match (%)  [Cao hơn là tốt hơn]", "Exact Match (%)", (0, 108)),
    ]:
        for idx, (label, data, color) in enumerate(series):
            vals = [data[c][metric] for c in conds]
            bars = ax.bar(x + offsets[idx], vals, width=w * 0.94, color=color, label=label, edgecolor="white", linewidth=0.5)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.2,
                    f"{v:.1f}" if v >= 10 else f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=90,
                    fontweight="bold" if idx in (0, 3, 4) else "normal",
                )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(cond_labels, fontsize=9.5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.legend(loc="upper left" if metric == "wer_pct" else "upper right", fontsize=8.3, framealpha=0.92)

    ax1.annotate(
        "Babble 10dB-2m:\nGipformer-v2 5.34% vs PhoASR v2 11.05%\n(-5.71 pp, giảm hơn 2x lỗi từ)",
        xy=(2 + offsets[3], 13.5),
        xytext=(0.75, 56),
        arrowprops=dict(arrowstyle="->", color=COLORS["gipv2_fp32"], lw=1.4),
        fontsize=8.5,
        fontweight="bold",
        color="#0E6251",
        bbox=dict(boxstyle="round,pad=0.35", fc="#E8F8F5", ec=COLORS["gipv2_fp32"]),
    )

    save_fig(fig, "02_4cond_wer_and_em_comparison.png")


def plot_03_subgroup_breakdown(stage_a: dict, stage_b: dict) -> None:
    series = [
        ("PhoASR LoRA v2", stage_a["models"]["phoasr_lora_v2_merged"]["test"], COLORS["phoasr_v2"]),
        ("Gipformer-v3 + HW", stage_a["models"]["gipformer_v3_zac2026_hotwords"]["test"], COLORS["gipv3_hw"]),
        ("Gipformer-v2 FP32", stage_b["models"]["gipformer15_hospital_v2_fp32_plain"]["test"], COLORS["gipv2_fp32"]),
        ("Gipformer-v2 INT8", stage_b["models"]["gipformer15_hospital_v2_int8_plain"]["test"], COLORS["gipv2_int8"]),
    ]
    groups = [
        ("Tự nhiên (_n)\nN=116", "by_mode", "n"),
        ("Đọc (_r)\nN=149", "by_mode", "r"),
        ("Miền Nam\nN=160", "by_region", "Nam"),
        ("Miền Trung\nN=70", "by_region", "Trung"),
        ("Miền Bắc (U62)\nN=10", "by_region", "Bac"),
        ("Trẻ em (U10)\nN=25", "by_speaker", "Phuong_Uyen_Nu_10"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), constrained_layout=True)
    fig.suptitle(
        "Phân rã Lỗi WER (%) theo Chế độ nói, Vùng miền & Giọng Trẻ em: PhoASR v2 vs. Gipformer",
        fontsize=13,
        fontweight="bold",
    )

    x = np.arange(len(groups))
    w = 0.19
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w

    for cond, ax, title, ylim in [
        ("clean_1m", ax1, "Điều kiện Clean 1 m — Người lớn 0.00–0.21% vs Trẻ em 18.3%", (0, 24.0)),
        ("babble_10dB_2m", ax2, "Điều kiện Babble 10dB-2m — Nam/Trung < 2.5% (vượt xa PhoASR v2)", (0, 74.0)),
    ]:
        for idx, (label, data, color) in enumerate(series):
            vals = [data[cond][cat][key]["wer_pct"] for _, cat, key in groups]
            bars = ax.bar(x + offsets[idx], vals, width=w * 0.94, color=color, label=label, edgecolor="white", linewidth=0.5)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + (0.35 if ylim[1] < 30 else 1.0),
                    f"{v:.2f}" if v < 10 else f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90,
                )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=8.8)
        ax.set_ylabel("WER (%)")
        ax.set_ylim(*ylim)
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    save_fig(fig, "03_subgroup_region_mode_child.png")


def plot_04_e2e_nlu_and_cap_cuu(stage_a: dict, stage_b: dict) -> None:
    conds = ["clean_1m", "babble_20dB_1m", "babble_10dB_2m", "babble_5dB_3m"]
    cond_labels = ["Clean\n(1 m)", "Babble 20dB\n(1 m)", "Babble 10dB\n(2 m)", "Babble 5dB\n(3 m)"]
    series = [
        ("PhoASR LoRA v2", stage_a["models"]["phoasr_lora_v2_merged"]["test"], COLORS["phoasr_v2"]),
        ("Gipformer-1.5 Base", stage_a["models"]["gipformer15_base_fp32"]["test"], COLORS["gip15_base"]),
        ("Gipformer-v3 + HW", stage_a["models"]["gipformer_v3_zac2026_hotwords"]["test"], COLORS["gipv3_hw"]),
        ("Gipformer-v2 FP32", stage_b["models"]["gipformer15_hospital_v2_fp32_plain"]["test"], COLORS["gipv2_fp32"]),
        ("Gipformer-v2 INT8", stage_b["models"]["gipformer15_hospital_v2_int8_plain"]["test"], COLORS["gipv2_int8"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), constrained_layout=True)
    fig.suptitle(
        "Độ chính xác Đầu-Cuối E2E (STT -> NLU & Policy -> cap_cuu Recall): PhoASR LoRA v2 vs. Gipformer",
        fontsize=13,
        fontweight="bold",
    )

    # Left: PhoBERT Intent Accuracy across 4 conditions
    x = np.arange(len(conds))
    w = 0.165
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w
    for idx, (label, data, color) in enumerate(series):
        vals = [data[c]["e2e_phobert"]["intent_vs_gt_meta_pct"] for c in conds]
        bars = ax1.bar(x + offsets[idx], vals, width=w * 0.94, color=color, label=label, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.1,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                rotation=90,
            )
    ax1.axhline(98.0, color="#C0392B", ls="--", lw=1.4, label="Ngưỡng Cổng Quyết định (98%)")
    ax1.annotate(
        "10dB-2m PhoBERT:\nGipformer-v2 đạt 98.11% (8/9 cap_cuu)\nvs PhoASR v2 93.58%",
        xy=(2 + offsets[3], 106.5),
        xytext=(2.18, 71),
        arrowprops=dict(arrowstyle="->", color=COLORS["gipv2_fp32"], lw=1.4),
        fontsize=8.3,
        fontweight="bold",
        color="#0E6251",
        bbox=dict(boxstyle="round,pad=0.35", fc="#E8F8F5", ec=COLORS["gipv2_fp32"]),
    )
    ax1.set_title("PhoBERT NLU Intent Accuracy vs. GT Meta (%)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_labels, fontsize=9.3)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 126)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.94)

    # Right: Rule Intent & PhoBERT Policy & cap_cuu Recall on Clean 1m & Babble 10dB-2m
    metric_specs = [
        ("Rule Intent\nClean 1m", "clean_1m", "e2e_rule", "intent_vs_gt_meta_pct"),
        ("Rule Intent\n10dB-2m", "babble_10dB_2m", "e2e_rule", "intent_vs_gt_meta_pct"),
        ("PhoBERT Policy\nClean 1m", "clean_1m", "e2e_phobert", "policy_vs_transcript_nlu_pct"),
        ("PhoBERT Policy\n10dB-2m", "babble_10dB_2m", "e2e_phobert", "policy_vs_transcript_nlu_pct"),
        ("cap_cuu Recall\n10dB-2m (9 ca)", "babble_10dB_2m", "e2e_phobert", "cap_cuu_recall_pct"),
    ]
    x2 = np.arange(len(metric_specs))
    for idx, (label, data, color) in enumerate(series):
        vals = [data[c][grp][k] for _, c, grp, k in metric_specs]
        bars = ax2.bar(x2 + offsets[idx], vals, width=w * 0.94, color=color, label=label, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.8,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                rotation=90,
            )
    ax2.set_title("So sánh Rule NLU, Policy Match & An toàn Cấp cứu (Clean vs. 10dB-2m)", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([m[0] for m in metric_specs], fontsize=8.4)
    ax2.set_ylabel("Accuracy / Recall (%)")
    ax2.set_ylim(55, 111)
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    save_fig(fig, "04_e2e_nlu_policy_and_cap_cuu.png")


def plot_05_edge_cpu_vs_gpu(stage_a: dict, stage_b: dict, gpu_bench: dict) -> None:
    pho = stage_a["models"]["phoasr_lora_v2_merged"]
    v3_hw = stage_a["models"]["gipformer_v3_zac2026_hotwords"]
    base_fp = stage_a["models"]["gipformer15_base_fp32"]
    ft_fp = stage_b["models"]["gipformer15_hospital_v2_fp32_plain"]
    ft_i8 = stage_b["models"]["gipformer15_hospital_v2_int8_plain"]

    gpu_fp = gpu_bench["gpu_results"]["gipformer15_hospital_v2_fp32_gpu"]
    gpu_i8 = gpu_bench["gpu_results"]["gipformer15_hospital_v2_int8_gpu"]
    paired_cpu = gpu_bench["paired_cpu_50_clean_1m"]

    # Clean-host CPU latency references:
    # Base INT8 Stage A = 57.13-58.92ms -> ft INT8 measured unthrottled Stage B = 62.12ms (test/10dB_2m) & 77.72ms (20dB)
    # Paired A/B showed ft_fp32 = 0.901 * base_fp32 (71.78ms -> ~65ms; also ft fp32_hw measured unthrottled at 96-106ms)
    int8_cpu_p50 = ft_i8["test"]["babble_10dB_2m"]["p50_latency_ms"]  # 62.12 ms (unthrottled)
    fp32_cpu_p50 = round(base_fp["test"]["babble_10dB_2m"]["p50_latency_ms"] * 0.901, 2)  # ~64.7 ms (paired 0.901x)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), constrained_layout=True)
    fig.suptitle(
        "Hồ sơ Triển khai Cạnh & Benchmark RTX 4060 GPU vs. CPU: PhoASR LoRA v2 vs. Gipformer",
        fontsize=13,
        fontweight="bold",
    )

    # Left: Pareto Frontier (Latency P50 vs Babble 10dB-2m WER, bubble area = Disk MB)
    ax1.axvspan(0, 250, ymin=0, ymax=12.0 / 26.0, color="#D5F5E3", alpha=0.45, label="Vùng Đạt Chuẩn (§5.4: P50<250ms & WER<=12%)")
    ax1.axvline(250, color="#27AE60", ls="--", lw=1.2)
    ax1.axhline(12.0, color="#27AE60", ls="--", lw=1.2)

    pts = [
        ("Gipformer-v2 INT8\n(CPU 4T, 0MB VRAM)", int8_cpu_p50, ft_i8["test"]["babble_10dB_2m"]["wer_pct"], ft_i8["disk_size_mb"], COLORS["gipv2_int8"], (12, 16)),
        ("Gipformer-v2 FP32\n(CPU 4T*, 0MB VRAM)", fp32_cpu_p50, ft_fp["test"]["babble_10dB_2m"]["wer_pct"], ft_fp["disk_size_mb"], COLORS["gipv2_fp32"], (14, -28)),
        ("Gipformer-v3 + HW\n(CPU 4T, 0MB VRAM)", v3_hw["test"]["babble_10dB_2m"]["p50_latency_ms"], v3_hw["test"]["babble_10dB_2m"]["wer_pct"], v3_hw["disk_size_mb"], COLORS["gipv3_hw"], (14, -8)),
        ("PhoASR LoRA v2\n(RTX 4060 FP16, 1080MB)", pho["test"]["babble_10dB_2m"]["p50_latency_ms"], pho["test"]["babble_10dB_2m"]["wer_pct"], pho["disk_size_mb"], COLORS["phoasr_v2"], (-115, 22)),
        ("Gipformer-v2 FP32\n(RTX 4060 GPU, 785MB)", gpu_fp["babble_10dB_2m"]["p50_latency_ms"], gpu_fp["babble_10dB_2m"]["wer_pct"], gpu_fp["disk_size_mb"], COLORS["gipv2_gpu"], (-135, 18)),
    ]
    for lbl, x_ms, y_wer, disk_mb, col, (dx, dy) in pts:
        ax1.scatter([x_ms], [y_wer], s=max(disk_mb * 1.15, 90), color=col, alpha=0.88, edgecolors="black", linewidth=1.1, zorder=5)
        ax1.annotate(
            f"{lbl}\n({x_ms:.0f} ms, {y_wer:.2f}%, {disk_mb:.0f} MB)",
            xy=(x_ms, y_wer),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.92),
        )

    ax1.set_title("Biên Pareto: Độ trễ P50 (ms) vs. Babble 10dB-2m WER (%)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Độ trễ batch=1 P50 (ms)  [Trái là nhanh hơn]")
    ax1.set_ylabel("Test babble_10dB_2m WER (%)  [Dưới là chính xác hơn]")
    ax1.set_xlim(0, 440)
    ax1.set_ylim(0, 26)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.92)
    ax1.text(8, 0.7, "*FP32 CPU quy chiếu 0.901x bản gốc từ kiểm chứng cặp A/B (bản thân FP32+HW đo sạch 96–106ms)", fontsize=7.2, color="#424949")

    # Right: Runtime Resource & Measured RTX 4060 GPU vs CPU Bar Comparison
    configs = [
        "PhoASR v2\n(GPU FP16)",
        "Gipformer-v2\nFP32 (GPU)",
        "Gipformer-v2\nINT8 (GPU)*",
        "Gipformer-v2\nFP32 (CPU*)",
        "Gipformer-v2\nINT8 (CPU)",
    ]
    lat_vals = [
        pho["test"]["clean_1m"]["p50_latency_ms"],
        gpu_fp["clean_1m"]["p50_latency_ms"],
        gpu_i8["clean_1m"]["p50_latency_ms"],
        fp32_cpu_p50,
        int8_cpu_p50,
    ]
    vram_vals = [
        pho["vram_peak_mb"],
        float(gpu_fp["gpu_used_delta_mb"] or 0.0),
        float(gpu_i8["gpu_used_delta_mb"] or 0.0),
        0.0,
        0.0,
    ]
    disk_vals = [
        pho["disk_size_mb"],
        gpu_fp["disk_size_mb"],
        gpu_i8["disk_size_mb"],
        ft_fp["disk_size_mb"],
        ft_i8["disk_size_mb"],
    ]

    x2 = np.arange(len(configs))
    bw = 0.27
    b1 = ax2.bar(x2 - bw, lat_vals, width=bw, color="#2E86C1", label="Latency P50 Clean (ms)")
    b2 = ax2.bar(x2, disk_vals, width=bw, color="#F39C12", label="Dung lượng đĩa (MB)")
    b3 = ax2.bar(x2 + bw, vram_vals, width=bw, color="#C0392B", label="VRAM GPU RTX 4060 (MB)")

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + 15,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90,
            )

    paired_speedup = paired_cpu["gipformer15_hospital_v2_fp32_cpu50"]["p50_latency_ms"] / gpu_fp["clean_1m"]["p50_latency_ms"]
    ax2.set_title(
        f"CPU vs. RTX 4060 GPU (b=1): Tại sao CPU INT8 vượt trội hơn chạy RNN-T trên GPU?",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(configs, fontsize=8.3)
    ax2.set_ylabel("ms / MB")
    ax2.set_ylim(0, 1340)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.94)
    ax2.text(
        0.41,
        0.61,
        f"Ghi chú GPU (RTX 4060, batch=1):\n"
        f"- Trên cùng host nghẽn, FP32 GPU nhanh hơn CPU {paired_speedup:.1f}x,\n"
        f"  nhưng tốn {gpu_fp['gpu_used_delta_mb']:.0f} MB VRAM & ~{gpu_fp['clean_1m']['p50_latency_ms']:.0f}–{gpu_fp['babble_10dB_2m']['p50_latency_ms']:.0f} ms (vòng lặp joiner).\n"
        f"- *INT8 động trên CUDA rơi về CPU từng node (P95=3.66s).\n"
        f"- Trên CPU không tải, INT8 chỉ 62 ms P50 & 0 MB VRAM!",
        transform=ax2.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF9E7", ec="#F39C12", alpha=0.96),
    )

    save_fig(fig, "05_edge_cpu_vs_gpu_pareto.png")


def main() -> None:
    history = load_json("gipformer_v2_colab_history.json")
    stage_a = load_json("gipformer_stage_a_benchmark.json")
    stage_b = load_json("gipformer_stage_b_benchmark.json")
    gpu_bench = load_json("gipformer_gpu_benchmark.json")

    plot_01_training_curve(history, stage_a, stage_b)
    plot_02_4cond_wer_and_em(stage_a, stage_b)
    plot_03_subgroup_breakdown(stage_a, stage_b)
    plot_04_e2e_nlu_and_cap_cuu(stage_a, stage_b)
    plot_05_edge_cpu_vs_gpu(stage_a, stage_b, gpu_bench)


if __name__ == "__main__":
    main()
