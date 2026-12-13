#!/usr/bin/env python3
"""Generate concise, visual charts, prediction galleries, and Markdown report
from the Hospital+Public YOLO26 merged benchmark outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
VIZ_DIR = RESULTS_DIR / "visualizations"
MERGED_DIR = REPO_ROOT / "data" / "hospital_merged_yolo26_v2"

CLASS_NAMES_17 = [
    "patient", "doctor", "wheelchair", "queue_kiosk", "reception_counter",
    "sanitizer_stand", "pccc_station", "medical_waste_bin", "water_dispenser",
    "wc_station", "elevator_doors", "hospital_bed", "stretcher_cart",
    "iv_stand", "medical_trolley", "vital_monitor", "hospital_chair",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _configure_fonts() -> None:
    """Configure crisp readable font stack (including Vietnamese Unicode glyphs on macOS)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial Unicode MS", "Helvetica Neue", "DejaVu Sans", "Arial"],
            "font.size": 10,
            "axes.edgecolor": "#CCCCCC",
        }
    )


def plot_overall_comparison(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """Create 2x2 visual chart comparing milestones across Real 2-cls, Patient CCTV, Sim 2-cls & Sim 17-cls."""
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=170)
    fig.patch.set_facecolor("white")

    names = [label for label, _ in models]
    x = np.arange(len(names))
    w = 0.25

    panels = [
        ("1. Real Public Test (2 lớp: patient & doctor)", "real_2class"),
        ("2. Real CCTV Bệnh Nhân Mới (lớp: patient)", "test_patient_cctv_strict"),
        ("3. Sim Godot Test (2 lớp: patient & doctor)", "sim_2class"),
        ("4. Sim Godot Test (Đủ 17 lớp: chống quên thiết bị)", "sim_17class_custom"),
    ]

    colors = ["#3B75AF", "#EF8636", "#519E3E"]

    for ax, (title, main_key) in zip(axes.flat, panels):
        map50_vals = []
        map_vals = []
        f1_vals = []
        for _, m in models:
            sl = m["slices"].get(main_key, {})
            map50_vals.append(sl.get("mAP50", 0.0))
            map_vals.append(sl.get("mAP50_95", 0.0))
            f1_vals.append(sl.get("op_f1", 0.0))

        b1 = ax.bar(x - w, map50_vals, width=w, label="mAP@50 (%)", color=colors[0])
        b2 = ax.bar(x, map_vals, width=w, label="mAP@50-95 (%)", color=colors[1])
        b3 = ax.bar(x + w, f1_vals, width=w, label="F1 @ conf=0.25 (%)", color=colors[2])

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.2,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=12, ha="right")
        ax.set_ylim(0, 114)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].legend(loc="upper left", frameon=True, fontsize=9)
    fig.suptitle(
        "So Sánh Hiệu Năng YOLO26n Qua 5 Cột Mốc (Pretrained → Hospital Cũ → Phase 1 → Phase 2)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_real_patient_doctor_progress(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """Plot Real-world per-class progress: patient vs doctor vs person-unified across milestones."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=170)
    fig.patch.set_facecolor("white")

    names = [label for label, _ in models]
    x = np.arange(len(names))
    w = 0.25

    pat_vals, doc_vals, uni_vals = [], [], []
    for _, m in models:
        r2_pc = m["slices"]["real_2class"]["per_class"]
        pat_vals.append(r2_pc.get("patient", {}).get("mAP50", 0.0))
        doc_vals.append(r2_pc.get("doctor", {}).get("mAP50", 0.0))
        uni_vals.append(m["slices"]["real_person_unified"]["mAP50"])

    b1 = ax.bar(x - w, pat_vals, width=w, label="Patient (mAP@50)", color="#E67E22")
    b2 = ax.bar(x, doc_vals, width=w, label="Doctor (mAP@50)", color="#2E86C1")
    b3 = ax.bar(x + w, uni_vals, width=w, label="Person Unified: Patient ∪ Doctor (mAP@50)", color="#27AE60")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_title("Bước Nhảy Nhận Diện Người Thật (Real Public Test): Patient vs Doctor vs Person-Unified", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("mAP@50 (%)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_17(base_label: str, base_m: dict[str, Any], new_label: str, new_m: dict[str, Any], out_path: Path) -> None:
    """Horizontal bar chart comparing all 17 classes on Sim Hospital Test (anti-forgetting)."""
    base_pc = base_m["slices"].get("sim_17class_official_val", base_m["slices"]["sim_17class_custom"])["per_class"]
    new_pc = new_m["slices"].get("sim_17class_official_val", new_m["slices"]["sim_17class_custom"])["per_class"]

    classes = list(reversed(CLASS_NAMES_17))
    base_vals = [base_pc.get(c, {}).get("mAP50", 0.0) for c in classes]
    new_vals = [new_pc.get(c, {}).get("mAP50", 0.0) for c in classes]

    y = np.arange(len(classes))
    h = 0.36
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=170)
    fig.patch.set_facecolor("white")

    ax.barh(y - h / 2, base_vals, height=h, label=f"{base_label} (mAP@50)", color="#88A0B8")
    ax.barh(y + h / 2, new_vals, height=h, label=f"{new_label} (mAP@50)", color="#2CA02C")

    for i, (bv, nv) in enumerate(zip(base_vals, new_vals)):
        diff = nv - bv
        sign = "+" if diff >= 0 else ""
        ax.text(max(bv, nv) + 0.8, i, f"{nv:.1f}% ({sign}{diff:.1f})", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=9.5)
    ax.set_xlim(0, 114)
    ax.set_xlabel("mAP@50 (%)")
    ax.set_title("Chi Tiết 17 Lớp Trên Tập Sim Test (Official Val): Kiểm Tra Chống Quên", fontsize=12, fontweight="bold", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_real_sim_tradeoff_and_errors(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """Plot 2D Real vs Sim trajectory + TP/FN/FP operating breakdown across Real, CCTV, and Sim."""
    _configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.0), dpi=170, gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor("white")

    # Left Panel: 2D Real (X) vs Sim (Y) Trade-off
    ax = axes[0]
    xs = [m["slices"]["real_2class"]["mAP50"] for _, m in models]
    ys = [m["slices"]["sim_17class_custom"]["mAP50"] for _, m in models]
    labels = [lbl.replace("\n", " ") for lbl, _ in models]
    pt_colors = ["#7F8C8D", "#95A5A6", "#E67E22", "#2E86C1", "#27AE60"]

    ax.axvspan(65, 100, ymin=0.84, ymax=1.0, color="#EAFAF1", alpha=0.9, zorder=0)
    ax.text(82.5, 96.5, "Vùng Lý Tưởng\n(Giỏi cả Real & Sim)", ha="center", va="center", fontsize=9, fontweight="bold", color="#1E8449")
    ax.plot(xs, ys, linestyle="--", color="#5D6D7E", linewidth=1.6, alpha=0.75, zorder=1)
    for idx in range(len(xs) - 1):
        ax.annotate(
            "",
            xy=(xs[idx + 1], ys[idx + 1]),
            xytext=(xs[idx], ys[idx]),
            arrowprops={"arrowstyle": "->", "color": "#5D6D7E", "lw": 1.4, "shrinkA": 6, "shrinkB": 8},
            zorder=2,
        )

    offsets = [(10, 6), (-8, 12), (8, -28), (-62, -32), (8, -32)]
    for idx, (x, y, lbl) in enumerate(zip(xs, ys, labels)):
        sz = 190 if idx == len(xs) - 1 else 120
        ax.scatter(x, y, s=sz, color=pt_colors[idx % len(pt_colors)], edgecolors="white", linewidth=1.5, zorder=3)
        ox, oy = offsets[idx % len(offsets)]
        cctv = models[idx][1]["slices"]["test_patient_cctv_strict"]["mAP50"]
        note = f"{lbl}\n({x:.1f}%, {y:.1f}%)"
        if idx >= 3:
            note += f"\nCCTV={cctv:.1f}%"
        ax.annotate(
            note,
            (x, y),
            xytext=(ox, oy),
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "color": "#AEB6BF", "lw": 0.8} if idx >= 1 else None,
            fontsize=8.0,
            fontweight="bold" if idx == len(xs) - 1 else "normal",
            color="#1B4F72" if idx == 3 else ("#145A32" if idx == 4 else "#2C3E50"),
        )

    ax.set_xlim(-3, 102)
    ax.set_ylim(-4, 107)
    ax.set_xlabel("Real Public 2-Class mAP@50 (%)  [Bệnh viện thật]")
    ax.set_ylabel("Sim Godot 17-Class mAP@50 (%)  [Mô phỏng & 15 thiết bị]")
    ax.set_title("1. Dịch Chuyển Real ↔ Sim Qua 5 Cột Mốc", fontsize=11.5, fontweight="bold", pad=22)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right Panel: Operating-point TP/FN + FP counts (v6, v7, P1, P2) across Real, CCTV, Sim
    ax2 = axes[1]
    focus = [m for m in models[1:]]  # skip COCO pretrained for crisp hospital comparison
    domain_specs = [
        ("Real (127 GT)", "real_2class"),
        ("CCTV Patient (41 GT)", "test_patient_cctv_strict"),
        ("Sim 17-Cls (3082 GT)", "sim_17class_custom"),
    ]
    row_labels, tp_pcts, fn_pcts, meta_texts = [], [], [], []
    for d_name, s_key in domain_specs:
        for m_lbl, m in focus:
            sl = m["slices"][s_key]
            tp, fp, fn = sl["op_tp"], sl["op_fp"], sl["op_fn"]
            tot = max(1, tp + fn)
            row_labels.append(f"{d_name} | {m_lbl.replace(chr(10), ' ')}")
            tp_pcts.append(tp / tot * 100.0)
            fn_pcts.append(fn / tot * 100.0)
            meta_texts.append(f"Đúng {tp}/{tot} | Sót {fn} | Nhầm FP={fp}")

    y_pos = np.arange(len(row_labels))[::-1]
    ax2.barh(y_pos, tp_pcts, height=0.62, color="#27AE60", label="Bắt đúng (TP %)")
    ax2.barh(y_pos, fn_pcts, left=tp_pcts, height=0.62, color="#F5B7B1", label="Bỏ sót (FN %)")

    for yp, txt in zip(y_pos, meta_texts):
        is_p2 = "Phase 2" in row_labels[len(y_pos) - 1 - yp]
        ax2.text(101.5, yp, txt, va="center", ha="left", fontsize=8.0, fontweight="bold" if is_p2 else "normal")

    ax2.axhline(7.5, color="#CCCCCC", linestyle="--", linewidth=1.0)
    ax2.axhline(3.5, color="#CCCCCC", linestyle="--", linewidth=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(row_labels, fontsize=8.3)
    ax2.set_xlim(0, 162)
    ax2.set_xlabel("Tỷ lệ trên tổng nhãn thật @ conf=0.25 (%)")
    ax2.set_title("2. Bắt Đúng (TP) vs Bỏ Sót (FN) vs Báo Nhầm (FP) Trên Real & Sim", fontsize=11.5, fontweight="bold", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=True, fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Tổng Quan Real ↔ Sim Sau Finetune: Không Đánh Đổi Mô Phỏng Để Lấy Ảnh Thật", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sim_17cls_deepdive(base_m: dict[str, Any], new_m: dict[str, Any], out_path: Path) -> None:
    """Plot per-class Delta (mAP50 & mAP50-95) and Precision-vs-Recall map on Sim 17-class."""
    _configure_fonts()
    v7_pc = base_m["slices"]["sim_17class_custom"]["per_class"]
    p2_pc = new_m["slices"]["sim_17class_custom"]["per_class"]

    classes_sorted = sorted(
        CLASS_NAMES_17,
        key=lambda c: p2_pc[c]["mAP50"] - v7_pc[c]["mAP50"],
    )
    d50 = [p2_pc[c]["mAP50"] - v7_pc[c]["mAP50"] for c in classes_sorted]
    d95 = [p2_pc[c]["mAP50_95"] - v7_pc[c]["mAP50_95"] for c in classes_sorted]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=170, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    # Left: Delta mAP50 and Delta mAP50-95
    ax = axes[0]
    y = np.arange(len(classes_sorted))
    h = 0.36
    c50 = ["#27AE60" if v >= 0 else "#E74C3C" for v in d50]
    c95 = ["#2E86C1" if v >= 0 else "#F39C12" for v in d95]
    ax.barh(y + h / 2, d50, height=h, color=c50, alpha=0.92)
    ax.barh(y - h / 2, d95, height=h, color=c95, alpha=0.85)
    ax.axvline(0.0, color="#333333", linewidth=1.1)

    for i, (v50, v95) in enumerate(zip(d50, d95)):
        ax.text(max(v50, v95, 0) + 0.4, i, f"50:{v50:+.1f} | 95:{v95:+.1f}", va="center", ha="left", fontsize=7.6)

    ax.set_yticks(y)
    ax.set_yticklabels(classes_sorted, fontsize=9.0)
    ax.set_xlim(-11.5, 16.5)
    ax.set_xlabel("Thay đổi so với Hospital v7-Boost gốc (điểm %)")
    ax.set_title("1. Biến Động 17 Lớp Trên Sim (Phase 2 E4 vs v7-Boost)", fontsize=11.5, fontweight="bold")
    legend_handles = [
        Patch(facecolor="#27AE60", label="Δ mAP@50 Tăng"),
        Patch(facecolor="#E74C3C", label="Δ mAP@50 Giảm"),
        Patch(facecolor="#2E86C1", label="Δ mAP@50-95 Tăng"),
        Patch(facecolor="#F39C12", label="Δ mAP@50-95 Giảm"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=7.8, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Precision vs Recall scatter grouped semantically
    ax2 = axes[1]
    person_set = {"patient", "doctor"}
    med_set = {"wheelchair", "hospital_bed", "stretcher_cart", "iv_stand", "medical_trolley", "vital_monitor"}
    group_cfg = [
        ("Con người (2 lớp)", person_set, "#E67E22", "D"),
        ("Thiết bị Y tế & Di chuyển (6 lớp)", med_set, "#2E86C1", "o"),
        ("Cơ sở vật chất & Tiện ích (9 lớp)", set(CLASS_NAMES_17) - person_set - med_set, "#27AE60", "s"),
    ]
    ax2.axvspan(88, 102, ymin=0.66, ymax=1.0, color="#EAFAF1", alpha=0.75, zorder=0)
    ax2.axhline(80, color="#BDC3C7", linestyle=":", linewidth=1.1)
    ax2.axvline(90, color="#BDC3C7", linestyle=":", linewidth=1.1)
    ax2.text(93.8, 99.0, "Chuẩn mạnh (>88% P, >80% R)", fontsize=8.5, fontweight="bold", color="#1E8449", ha="center")

    for g_label, g_cls, g_col, g_marker in group_cfg:
        gx = [p2_pc[c]["precision"] for c in CLASS_NAMES_17 if c in g_cls]
        gy = [p2_pc[c]["recall"] for c in CLASS_NAMES_17 if c in g_cls]
        ax2.scatter(gx, gy, s=95, c=g_col, marker=g_marker, label=g_label, edgecolors="white", linewidth=1.1, zorder=3)

    label_offsets = {
        "water_dispenser": (8, 2),
        "stretcher_cart": (-78, 8),
        "vital_monitor": (-25, -14),
        "medical_trolley": (-38, -13),
        "sanitizer_stand": (-45, -12),
        "patient": (4, 7),
        "elevator_doors": (-76, -13),
        "wc_station": (-55, 7),
        "doctor": (-68, -4),
        "hospital_bed": (-75, 10),
        "pccc_station": (-10, -18),
        "queue_kiosk": (-5, 14),
    }
    for c in CLASS_NAMES_17:
        px, py = p2_pc[c]["precision"], p2_pc[c]["recall"]
        if c in label_offsets:
            ox, oy = label_offsets[c]
            ax2.annotate(f"{c} ({px:.0f}/{py:.0f})", (px, py), xytext=(ox, oy), textcoords="offset points", fontsize=7.6)

    ax2.set_xlim(86, 101.8)
    ax2.set_ylim(51, 101.5)
    ax2.set_xlabel("Precision trên Sim (%)  [Ít báo nhầm]")
    ax2.set_ylabel("Recall trên Sim (%)  [Ít bỏ sót]")
    ax2.set_title("2. Điểm Mạnh & Điểm Yếu Từng Lớp Sim (Precision vs Recall @ E4)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Phân Tích Sâu Trên Tập Sim 17 Lớp Sau Finetune (Custom Evaluator trên 884 Ảnh Test)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_real_pr_and_val_patient(
    models: list[tuple[str, dict[str, Any]]],
    summaries: list[tuple[str, dict[str, Any]]],
    out_path: Path,
) -> None:
    """Plot Real Precision/Recall breakdown (patient, doctor, CCTV) + Phase 2 val_real_patient curve."""
    _configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=170)
    fig.patch.set_facecolor("white")

    # Left: Precision vs Recall across v7-Boost -> Phase 1 -> Phase 2 on Real Test slices
    ax = axes[0]
    focus = models[2:]  # v7-Boost, Phase 1 (E3), Phase 2 Champion (E4)
    cats = ["Patient P", "Patient R", "Doctor P", "Doctor R", "CCTV Pat P", "CCTV Pat R"]
    x = np.arange(len(cats))
    w = 0.25
    cols = ["#E67E22", "#2E86C1", "#27AE60"]

    for idx, (lbl, m) in enumerate(focus):
        r2_pc = m["slices"]["real_2class"]["per_class"]
        cctv = m["slices"]["test_patient_cctv_strict"]
        vals = [
            r2_pc["patient"]["precision"],
            r2_pc["patient"]["recall"],
            r2_pc["doctor"]["precision"],
            r2_pc["doctor"]["recall"],
            cctv["precision"],
            cctv["recall"],
        ]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=lbl.replace("\n", " "), color=cols[idx])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_title("1. Precision (P) vs Recall (R) Trên Ảnh Thật & CCTV", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Phase 2 val_real_patient trajectory (E4 vs E5 vs Phase 1 E3 anchor)
    ax2 = axes[1]
    v2_palette = {"E4_phase2_v2": "#8E44AD", "E5_phase2_warm": "#F39C12"}
    for lbl, s in summaries:
        hist = [e for e in s.get("epoch_history", []) if "val_real_patient_mAP50" in e]
        if not hist:
            continue
        eps = [e["epoch"] for e in hist]
        pat50 = [e["val_real_patient_mAP50"] for e in hist]
        pat95 = [e["val_real_patient_mAP50_95"] for e in hist]
        col = v2_palette.get(lbl, "#27AE60")
        ax2.plot(eps, pat50, marker="o", linewidth=2.3, color=col, label=f"{lbl} — val_real_patient mAP@50")
        ax2.plot(eps, pat95, marker="s", linewidth=1.6, linestyle="--", color=col, alpha=0.75, label=f"{lbl} — mAP@50-95")

    ax2.axhline(24.63, color="#2E86C1", linestyle=":", linewidth=1.8, label="Phase 1 (E3) trên val_v2: 24.6%")
    ax2.axhline(16.24, color="#95A5A6", linestyle=":", linewidth=1.5, label="v7-Boost gốc trên val_v2: 16.2%")
    ax2.set_title("2. Bước Nhảy Lớp Bệnh Nhân Mới Trên Validation v2", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP (%)")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.70), fontsize=7.8, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Chi Tiết Cải Thiện Trên Ảnh Thật (Real PR & Quá Trình Học Bệnh Nhân Phase 2)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_val_ab_curves(summaries: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """Plot validation-only A/B tuning curves (Real vs Sim vs Composite) across runs."""
    _configure_fonts()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=170)
    fig.patch.set_facecolor("white")
    palette = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#FF7F0E"]

    for idx, (label, s) in enumerate(summaries):
        hist = s.get("epoch_history", [])
        if not hist:
            continue
        eps = [e["epoch"] for e in hist]
        real_50 = [e["val_real_mAP50"] for e in hist]
        sim_50 = [e["val_sim_mAP50"] for e in hist]
        comp = [e["composite_score"] for e in hist]
        col = palette[idx % len(palette)]
        axes[0].plot(eps, real_50, marker="o", linewidth=2, label=label, color=col)
        axes[1].plot(eps, sim_50, marker="s", linewidth=2, label=label, color=col)
        axes[2].plot(eps, comp, marker="^", linewidth=2, label=label, color=col)

    titles = [
        "Val Real (2 lớp: patient & doctor) mAP@50 (%)",
        "Val Sim Hospital (17 lớp) mAP@50 (%)",
        "Composite Val Score (chọn model không chạm Test)",
    ]
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Quá Trình Thử Nghiệm & Chọn Model Trên Tập Validation (Không Rò Rỉ Test)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _draw_boxes(img_bgr: np.ndarray, boxes: np.ndarray, confs: np.ndarray, clss: np.ndarray, title: str) -> np.ndarray:
    canvas = img_bgr.copy()
    colors = {0: (0, 179, 255), 1: (255, 121, 41)}  # BGR: amber=patient, blue=doctor
    for (x1, y1, x2, y2), cf, cid in zip(boxes, confs, clss):
        c = int(cid)
        col = colors.get(c, (0, 229, 255))
        cname = CLASS_NAMES_17[c] if c < len(CLASS_NAMES_17) else f"cls{c}"
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(canvas, p1, p2, col, 2)
        txt = f"{cname} {cf:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(canvas, (p1[0], max(0, p1[1] - th - 6)), (p1[0] + tw + 4, p1[1]), col, -1)
        cv2.putText(canvas, txt, (p1[0] + 2, max(th + 2, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def build_prediction_gallery(
    base_ckpt: Path,
    new_ckpt: Path,
    domain_prefix: str,
    out_path: Path,
    imgsz: int = 640,
    device: str = "mps",
    n_samples: int = 4,
    split_name: str = "test",
    merged_dir: Path = MERGED_DIR,
) -> None:
    """Save a side-by-side comparison grid (Baseline Hospital vs Champion) on held-out images."""
    img_dir = merged_dir / split_name / "images"
    test_imgs = sorted(img_dir.glob(f"{domain_prefix}*.jpg")) if domain_prefix else sorted(img_dir.glob("*.jpg"))
    if not test_imgs:
        return
    step = max(1, len(test_imgs) // n_samples)
    picked = [test_imgs[i * step] for i in range(min(n_samples, len(test_imgs)))]

    m_base = YOLO(str(base_ckpt))
    m_new = YOLO(str(new_ckpt))

    rows = []
    target_w, target_h = 480, 360
    for img_p in picked:
        bgr = cv2.imread(str(img_p))
        r1 = m_base.predict(str(img_p), imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        r2 = m_new.predict(str(img_p), imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]

        def _ext(r):
            if r.boxes is None or len(r.boxes) == 0:
                return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
            return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)

        b1, c1, k1 = _ext(r1)
        b2, c2, k2 = _ext(r2)
        v1 = cv2.resize(_draw_boxes(bgr, b1, c1, k1, f"Hospital Cu | {img_p.name[:24]}"), (target_w, target_h))
        v2 = cv2.resize(_draw_boxes(bgr, b2, c2, k2, f"Champion Moi | {img_p.name[:24]}"), (target_w, target_h))
        rows.append(np.hstack([v1, v2]))

    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark charts and galleries")
    parser.add_argument("--pretrained-json", required=True, type=Path)
    parser.add_argument("--v6-json", required=True, type=Path)
    parser.add_argument("--v7-json", required=True, type=Path)
    parser.add_argument("--phase1-json", type=Path, default=None)
    parser.add_argument("--new-json", required=True, type=Path)
    parser.add_argument("--base-ckpt", required=True, type=Path)
    parser.add_argument("--new-ckpt", required=True, type=Path)
    parser.add_argument("--merged-dir", type=Path, default=MERGED_DIR)
    parser.add_argument("--val-summaries", nargs="+", required=True, help="Pairs of label=path_to_val_summary.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    pre = _load_json(args.pretrained_json)
    v6 = _load_json(args.v6_json)
    v7 = _load_json(args.v7_json)
    new = _load_json(args.new_json)

    models_list: list[tuple[str, dict[str, Any]]] = [
        ("Pretrained\nCOCO", pre),
        ("Hospital\nv6 (cũ)", v6),
        ("Hospital\nv7-Boost", v7),
    ]
    if args.phase1_json is not None and args.phase1_json.exists():
        models_list.append(("Phase 1\n(3 Public)", _load_json(args.phase1_json)))
        models_list.append(("Phase 2\nChampion", new))
        new_lbl = "Phase 2 Champion"
    else:
        models_list.append(("Finetuned\nMới", new))
        new_lbl = "Finetuned Mới"

    plot_overall_comparison(models_list, VIZ_DIR / "merged_yolo26_model_comparison.png")
    plot_real_patient_doctor_progress(models_list, VIZ_DIR / "merged_yolo26_real_patient_doctor.png")
    plot_per_class_17("Hospital v7-Boost", v7, new_lbl, new, VIZ_DIR / "merged_yolo26_per_class_17.png")

    val_items = []
    for item in args.val_summaries:
        lbl, p = item.split("=", 1)
        val_items.append((lbl, _load_json(Path(p))))
    plot_val_ab_curves(val_items, VIZ_DIR / "merged_yolo26_val_ab_training.png")
    plot_real_sim_tradeoff_and_errors(models_list, VIZ_DIR / "merged_yolo26_real_vs_sim_tradeoff.png")
    plot_sim_17cls_deepdive(v7, new, VIZ_DIR / "merged_yolo26_sim_17cls_deepdive.png")
    plot_real_pr_and_val_patient(models_list, val_items, VIZ_DIR / "merged_yolo26_real_sim_pr_and_val4.png")

    build_prediction_gallery(
        args.base_ckpt,
        args.new_ckpt,
        "pub_",
        VIZ_DIR / "merged_yolo26_test_gallery_real.jpg",
        imgsz=args.imgsz,
        device=args.device,
        merged_dir=args.merged_dir,
    )
    build_prediction_gallery(
        args.base_ckpt,
        args.new_ckpt,
        "sim_",
        VIZ_DIR / "merged_yolo26_test_gallery_sim.jpg",
        imgsz=args.imgsz,
        device=args.device,
        merged_dir=args.merged_dir,
    )
    build_prediction_gallery(
        args.base_ckpt,
        args.new_ckpt,
        "",
        VIZ_DIR / "merged_yolo26_test_gallery_patient_cctv.jpg",
        imgsz=args.imgsz,
        device=args.device,
        split_name="test_patient_cctv",
        merged_dir=args.merged_dir,
    )
    print(f"✅ Generated all charts & visual galleries in {VIZ_DIR}")


if __name__ == "__main__":
    main()
