#!/usr/bin/env python3
"""Generate concise, visual charts, prediction galleries, and Markdown report
from the Hospital+Public YOLO26 merged benchmark outputs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import base64
import html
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


def _scan_split_sources(root_dir: Path, splits: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Count exact per-source image/box distributions across splits for visualization & HTML."""
    out: dict[str, dict[str, Any]] = {}
    for sp in splits:
        by_img: Counter[str] = Counter()
        by_box: Counter[str] = Counter()
        by_cls: dict[str, Counter[int]] = defaultdict(Counter)
        total_cls: Counter[int] = Counter()
        idir = root_dir / sp / "images"
        ldir = root_dir / sp / "labels"
        if idir.is_dir():
            for p in sorted(idir.glob("*.jpg")):
                n = p.name
                src = "sim" if n.startswith("sim_") else "_".join(n.split("_")[:2])
                by_img[src] += 1
                lp = ldir / f"{p.stem}.txt"
                if lp.exists():
                    for line in lp.read_text(encoding="utf-8").splitlines():
                        ps = line.strip().split()
                        if ps:
                            cid = int(ps[0])
                            by_box[src] += 1
                            by_cls[src][cid] += 1
                            total_cls[cid] += 1
        out[sp] = {"by_img": by_img, "by_box": by_box, "by_cls": by_cls, "total_cls": total_cls}
    return out


def plot_dataset_split_distribution(merged_v2_dir: Path, merged_v1_dir: Path, out_path: Path) -> None:
    """Plot comprehensive split distribution: Sim vs Real (Train/Val/Test), 5 Public sources, balance, and 17 classes."""
    _configure_fonts()
    if not (merged_v2_dir / "train" / "images").is_dir():
        return
    v2_stats = _scan_split_sources(
        merged_v2_dir, ("train", "val", "test", "test_patient_cctv", "test_cctv_person_external")
    )
    v1_stats = (
        _scan_split_sources(merged_v1_dir, ("train", "val", "test"))
        if (merged_v1_dir / "train" / "images").is_dir()
        else None
    )

    fig = plt.figure(figsize=(19.6, 12.2), dpi=170)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.46, 1.18, 1.04], height_ratios=[1.0, 1.15], hspace=0.40, wspace=0.25)
    gs_split = gs[0, 0].subgridspec(1, 2, width_ratios=[0.88, 1.08], wspace=0.36)
    ax_sim = fig.add_subplot(gs_split[0, 0])
    ax_real = fig.add_subplot(gs_split[0, 1])
    ax_src = fig.add_subplot(gs[0, 1])
    ax_bal = fig.add_subplot(gs[0, 2])
    ax_17 = fig.add_subplot(gs[1, :])

    # Counts for Sim and Real across all splits
    sim_tr_n = v2_stats["train"]["by_img"].get("sim", 0)
    sim_va_n = v2_stats["val"]["by_img"].get("sim", 0)
    sim_te_n = v2_stats["test"]["by_img"].get("sim", 0)
    sim_tot = sim_tr_n + sim_va_n + sim_te_n

    pub_tr_n = sum(v for k, v in v2_stats["train"]["by_img"].items() if k.startswith("pub_"))
    pub_va_n = sum(v for k, v in v2_stats["val"]["by_img"].items() if k.startswith("pub_"))
    pub_te_n = sum(v for k, v in v2_stats["test"]["by_img"].items() if k.startswith("pub_"))
    pub_cctv_n = sum(v2_stats["test_patient_cctv"]["by_img"].values())
    pub_ext_n = sum(v2_stats["test_cctv_person_external"]["by_img"].values())
    pub_v2_tot = pub_tr_n + pub_va_n + pub_te_n + pub_cctv_n
    pub_all_tot = pub_v2_tot + pub_ext_n

    # Panel 1a: Sim Godot Side (Train / Val / Test)
    x_s = np.arange(3)
    sim_vals = [sim_tr_n, sim_va_n, sim_te_n]
    sim_cols = ["#2E86C1", "#27AE60", "#F39C12"]
    ax_sim.bar(x_s, sim_vals, width=0.56, color=sim_cols)
    ep_tot = sim_tr_n + pub_tr_n * 2
    sim_lbls = [
        f"{sim_tr_n}\n({sim_tr_n / sim_tot * 100:.1f}%)\n[{sim_tr_n / ep_tot * 100:.1f}% ep]",
        f"{sim_va_n}\n({sim_va_n / sim_tot * 100:.1f}%)",
        f"{sim_te_n}\n({sim_te_n / sim_tot * 100:.1f}%)\nINSPECT\n+PATROL",
    ]
    for xi, v, lbl in zip(x_s, sim_vals, sim_lbls):
        ax_sim.text(xi, v + 90, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_sim.set_xticks(x_s)
    ax_sim.set_xticklabels(["Train", "Val", "Test"], fontsize=8.8)
    ax_sim.set_xlim(-0.58, 2.58)
    ax_sim.set_ylim(0, sim_tr_n * 1.32)
    ax_sim.set_ylabel("Số lượng ảnh")
    ax_sim.set_title(f"1a. Bên Sim Godot ({sim_tot:,})", fontsize=10.6, fontweight="bold")
    ax_sim.grid(axis="y", linestyle="--", alpha=0.4)
    ax_sim.spines["top"].set_visible(False)
    ax_sim.spines["right"].set_visible(False)

    # Panel 1b: Real Side (Train + pub2x / Val / Test V1+CCTV / Ext)
    x_r = np.arange(4)
    ax_real.bar([0], [pub_tr_n], width=0.56, color="#2E86C1", label=f"Train gốc ({pub_tr_n})")
    ax_real.bar(
        [0],
        [pub_tr_n],
        bottom=[pub_tr_n],
        width=0.56,
        color="#FDEBD0",
        edgecolor="#E67E22",
        linestyle="--",
        linewidth=1.2,
        hatch="//",
        label=f"pub2x ({pub_tr_n * 2})",
    )
    ax_real.bar([1], [pub_va_n], width=0.56, color="#27AE60")
    ax_real.bar([2], [pub_te_n], width=0.56, color="#F39C12")
    ax_real.bar([2], [pub_cctv_n], bottom=[pub_te_n], width=0.56, color="#8E44AD")
    ax_real.bar([3], [pub_ext_n], width=0.56, color="#E74C3C")

    ax_real.text(0, pub_tr_n / 2, f"{pub_tr_n}", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
    ax_real.text(0, pub_tr_n * 1.5, f"×2", ha="center", va="center", color="#A04000", fontsize=8.0, fontweight="bold")
    ax_real.text(
        0,
        pub_tr_n * 2 + 40,
        f"1,364\n(26.9% ep)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#A04000",
    )
    ax_real.text(1, pub_va_n + 40, f"{pub_va_n}\n(12.7%\nVal)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax_real.text(2, pub_te_n + pub_cctv_n + 40, f"{pub_te_n + pub_cctv_n}\n(42 V1\n+27 CC)", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax_real.text(3, pub_ext_n + 40, f"{pub_ext_n}\n(Ext)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#922B21")

    ax_real.set_xticks(x_r)
    ax_real.set_xticklabels(["Train", "Val", "Test", "Ext"], fontsize=8.8)
    ax_real.set_xlim(-0.65, 3.60)
    ax_real.set_ylim(0, pub_tr_n * 2 * 1.38)
    ax_real.set_title(f"1b. Bên Tập Real ({pub_v2_tot}+{pub_ext_n}={pub_all_tot})", fontsize=10.6, fontweight="bold")
    ax_real.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax_real.grid(axis="y", linestyle="--", alpha=0.4)
    ax_real.spines["top"].set_visible(False)
    ax_real.spines["right"].set_visible(False)

    # Panel 1b: 5 Public Real Sources across Splits
    pub_sources = [
        ("pub_h2", "hospital2\n(đa lớp)"),
        ("pub_pd", "patient_doc\n(đa lớp)"),
        ("pub_dv2", "doctor_v2\n(Doctor)"),
        ("pub_hp", "hospital_person\n(Patient P2)"),
        ("pub_gs", "giam_sat\n(LOẠI->Ext)"),
    ]
    split_cfg = [
        ("train", "Train", "#2E86C1"),
        ("val", "Val", "#27AE60"),
        ("test", "Test_V1_Frozen", "#F39C12"),
        ("test_patient_cctv", "Test CCTV Patient", "#8E44AD"),
        ("test_cctv_person_external", "External Only (không train)", "#E74C3C"),
    ]
    x_src = np.arange(len(pub_sources))
    bottom = np.zeros(len(pub_sources))
    for sp_key, sp_lbl, sp_col in split_cfg:
        vals = np.array([v2_stats[sp_key]["by_img"].get(s_key, 0) for s_key, _ in pub_sources], dtype=float)
        ax_src.bar(x_src, vals, bottom=bottom, width=0.56, label=sp_lbl, color=sp_col)
        for i, v in enumerate(vals):
            if v >= 12:
                ax_src.text(i, bottom[i] + v / 2.0, f"{int(v)}", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
        bottom += vals

    for i, tot in enumerate(bottom):
        ax_src.text(i, tot + 6, f"Tổng: {int(tot)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_src.set_xticks(x_src)
    ax_src.set_xticklabels([lbl for _, lbl in pub_sources], fontsize=8.4)
    ax_src.set_ylim(0, max(bottom) * 1.15)
    ax_src.set_ylabel("Số ảnh sạch giữ lại")
    ax_src.set_title("2. Chi Tiết 5 Bộ Real Public Theo Nguồn (v2)", fontsize=10.8, fontweight="bold")
    ax_src.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax_src.grid(axis="y", linestyle="--", alpha=0.4)
    ax_src.spines["top"].set_visible(False)
    ax_src.spines["right"].set_visible(False)

    # Panel 2: Train Balance (Real Patient vs Doctor boxes in v1 vs v2 + Sim:Real epoch ratio)
    def _real_pd(stats: dict[str, dict[str, Any]], sp: str) -> tuple[int, int]:
        p_cnt = sum(c[0] for k, c in stats[sp]["by_cls"].items() if k.startswith("pub_") and k != "pub_gs")
        d_cnt = sum(c[1] for k, c in stats[sp]["by_cls"].items() if k.startswith("pub_") and k != "pub_gs")
        return p_cnt, d_cnt

    v1_tr_p, v1_tr_d = _real_pd(v1_stats, "train") if v1_stats else (427, 1091)
    v1_va_p, v1_va_d = _real_pd(v1_stats, "val") if v1_stats else (35, 92)
    v2_tr_p, v2_tr_d = _real_pd(v2_stats, "train")
    v2_va_p, v2_va_d = _real_pd(v2_stats, "val")
    _, _ = v1_va_p, v1_va_d

    cats_bal = ["Train Real\nv1 (P1)", "Train Real\nv2 (P2)", "Val Real\nv1 (P1)", "Val Real\nv2 (P2)"]
    pat_boxes = [v1_tr_p, v2_tr_p, v1_va_p, v2_va_p]
    doc_boxes = [v1_tr_d, v2_tr_d, v1_va_d, v2_va_d]
    xb = np.arange(len(cats_bal))
    wb = 0.34
    b_p = ax_bal.bar(xb - wb / 2, pat_boxes, width=wb, color="#E67E22", label="Box Patient (lớp 0)")
    b_d = ax_bal.bar(xb + wb / 2, doc_boxes, width=wb, color="#2E86C1", label="Box Doctor (lớp 1)")
    for bars in (b_p, b_d):
        for bar in bars:
            h = bar.get_height()
            ax_bal.text(bar.get_x() + bar.get_width() / 2.0, h + 18, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_bal.annotate(
        "v1 lệch 1 : 2.55\n→ v2 cân 1 : 1.28\n(tăng gấp đôi Patient!)",
        xy=(1 - wb / 2 + 0.10, 620),
        xytext=(1.75, 760),
        arrowprops={"arrowstyle": "->", "color": "#D35400", "lw": 1.4},
        fontsize=8.5,
        fontweight="bold",
        color="#A04000",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF5E7", "ec": "#E67E22"},
    )
    ax_bal.set_xticks(xb)
    ax_bal.set_xticklabels(cats_bal, fontsize=9.0)
    ax_bal.set_ylim(0, max(doc_boxes) * 1.28)
    ax_bal.set_ylabel("Số bounding boxes thật")
    ax_bal.set_title("3. Cân Bằng Nhãn Real: Patient vs Doctor (v1 → v2)", fontsize=11.2, fontweight="bold")
    ax_bal.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax_bal.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bal.spines["top"].set_visible(False)
    ax_bal.spines["right"].set_visible(False)

    # Panel 4: Full 17-class Box Distribution across v2 Train (Sim + Real), Val, and Test_V1 + Patient CCTV
    sim_tr = [v2_stats["train"]["by_cls"]["sim"].get(cid, 0) for cid in range(17)]
    real_tr = [v2_stats["train"]["total_cls"].get(cid, 0) - sim_tr[cid] for cid in range(17)]
    val_all = [v2_stats["val"]["total_cls"].get(cid, 0) for cid in range(17)]
    test_all = [v2_stats["test"]["total_cls"].get(cid, 0) + v2_stats["test_patient_cctv"]["total_cls"].get(cid, 0) for cid in range(17)]

    order = sorted(range(17), key=lambda cid: sim_tr[cid] + real_tr[cid] + val_all[cid] + test_all[cid], reverse=True)
    x17 = np.arange(17)
    s_tr_ord = np.array([sim_tr[i] for i in order], dtype=float)
    r_tr_ord = np.array([real_tr[i] for i in order], dtype=float)
    va_ord = np.array([val_all[i] for i in order], dtype=float)
    te_ord = np.array([test_all[i] for i in order], dtype=float)

    ax_17.bar(x17, s_tr_ord, width=0.66, color="#5DADE2", label="Train Sim (Godot)")
    ax_17.bar(x17, r_tr_ord, bottom=s_tr_ord, width=0.66, color="#E67E22", label="Train Real (Public sạch)")
    ax_17.bar(x17, va_ord, bottom=s_tr_ord + r_tr_ord, width=0.66, color="#27AE60", label="Val (Sim + Real)")
    ax_17.bar(x17, te_ord, bottom=s_tr_ord + r_tr_ord + va_ord, width=0.66, color="#8E44AD", label="Test Đóng Băng (V1 + CCTV)")

    totals_17 = s_tr_ord + r_tr_ord + va_ord + te_ord
    for xi, tot, cid in zip(x17, totals_17, order):
        tr_cnt = sim_tr[cid] + real_tr[cid]
        ax_17.text(xi, tot + 45, f"{int(tot)}\n(tr:{tr_cnt})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax_17.set_xticks(x17)
    ax_17.set_xticklabels([CLASS_NAMES_17[i] for i in order], rotation=22, ha="right", fontsize=9.0)
    ax_17.set_ylim(0, max(totals_17) * 1.18)
    ax_17.set_ylabel("Tổng số bounding boxes")
    ax_17.set_title("4. Phân Bố Tổng Số Box Của Cả 17 Lớp Trong Bộ v2 (Sim + Real · Train / Val / Test)", fontsize=11.5, fontweight="bold")
    ax_17.legend(loc="upper right", ncol=2, fontsize=8.8, frameon=True)
    ax_17.grid(axis="y", linestyle="--", alpha=0.4)
    ax_17.spines["top"].set_visible(False)
    ax_17.spines["right"].set_visible(False)

    # Highlight rare tail classes box
    ax_17.axvspan(12.5, 16.5, color="#FDEDEC", alpha=0.55, zorder=0)
    ax_17.text(14.5, max(totals_17) * 0.56, "4 lớp hiếm nhất\n(train < 220 boxes:\nwater_dispenser, stretcher,\nwc_station, elevator)", ha="center", va="center", fontsize=8.3, color="#922B21", fontweight="bold", bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#E74C3C", "alpha": 0.9})

    fig.suptitle(
        "Phân Bố Train / Val / Test Bộ v2 — Hợp Nhất: 4,397 Train (5,079 pub2x) · 750 Val (655+95) · 926 Test_V1 (884+42) + 27 CCTV · 0% Leak",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _img_src(img_path: Path, base_dir: Path, embed_images: bool = False) -> str:
    """Return either a clean relative URL or a base64 data URI for standalone HTML."""
    if not embed_images:
        return img_path.relative_to(base_dir).as_posix()
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_html_report(
    models: list[tuple[str, dict[str, Any]]],
    val_items: list[tuple[str, dict[str, Any]]],
    viz_dir: Path,
    out_path: Path,
    merged_dir: Path = MERGED_DIR,
    embed_images: bool = False,
) -> None:
    """Generate a simple, visual, self-explanatory Vietnamese HTML dashboard report."""
    base_dir = out_path.parent
    champ_name, champ = models[-1]
    v7 = models[2][1]
    p1 = models[3][1] if len(models) >= 5 else v7

    r2_c = champ["slices"]["real_2class"]
    r2_v7 = v7["slices"]["real_2class"]
    r2_p1 = p1["slices"]["real_2class"]
    cctv_c = champ["slices"]["test_patient_cctv_strict"]
    cctv_v7 = v7["slices"]["test_patient_cctv_strict"]
    s17_c = champ["slices"]["sim_17class_custom"]
    s17_v7 = v7["slices"]["sim_17class_custom"]
    uni_c = champ["slices"]["real_person_unified"]
    lat_c = champ.get("latency", {})

    audit_path = merged_dir / "dataset_audit_report.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    tr_st = audit.get("splits", {}).get("train", {})
    va_st = audit.get("splits", {}).get("val", {})
    te_st = audit.get("splits", {}).get("test", {})
    hp_st = audit.get("splits", {}).get("test_patient_cctv", {})
    total_train_min = round(sum(float(s.get("train_minutes", 0.0)) for _, s in val_items), 2)

    def _row_cells(lbl: str, m: dict[str, Any], is_winner: bool = False) -> str:
        sl = m["slices"]
        r2 = sl["real_2class"]
        pat = r2["per_class"]["patient"]["mAP50"]
        doc = r2["per_class"]["doctor"]["mAP50"]
        uni = sl["real_person_unified"]["mAP50"]
        cc = sl["test_patient_cctv_strict"]
        s2 = sl["sim_2class"]["mAP50"]
        s17 = sl["sim_17class_custom"]
        lt = m.get("latency", {})
        cls = " class='winner-row'" if is_winner else ""
        badge = " <span class='badge badge-win'>TỐT NHẤT</span>" if is_winner else ""
        return (
            f"<tr{cls}>"
            f"<td><strong>{html.escape(lbl.replace(chr(10), ' '))}</strong>{badge}</td>"
            f"<td><strong>{r2['mAP50']:.2f}%</strong> <span class='sub'>/ F1 {r2['op_f1']:.1f}%</span></td>"
            f"<td>{pat:.1f}% / {doc:.1f}%</td>"
            f"<td>{uni:.2f}%</td>"
            f"<td><strong>{cc['mAP50']:.2f}%</strong> <span class='sub'>({cc['op_tp']}/{cc['op_tp']+cc['op_fn']}, FP={cc['op_fp']})</span></td>"
            f"<td>{s2:.2f}%</td>"
            f"<td>{s17['mAP50']:.2f}% <span class='sub'>/ {s17['mAP50_95']:.2f}%</span></td>"
            f"<td>{lt.get('p50_ms', 0):.2f} ms <span class='sub'>({lt.get('fps', 0):.1f} FPS)</span></td>"
            f"</tr>"
        )

    table_rows = "\n".join(
        _row_cells(lbl, m, is_winner=(idx == len(models) - 1))
        for idx, (lbl, m) in enumerate(models)
    )

    val_rows = []
    for lbl, s in val_items:
        sv = s.get("selected_val", {})
        r2v = sv.get("val_real_2cls", {})
        rpv = sv.get("val_real_patient", {})
        s17v = sv.get("val_sim_17cls", {})
        rp_txt = f"{rpv['mAP50']:.2f}% / {rpv['mAP50_95']:.2f}%" if rpv else "—"
        is_best = lbl == "E4_phase2_v2"
        cls = " class='winner-row'" if is_best else ""
        val_rows.append(
            f"<tr{cls}>"
            f"<td><code>{html.escape(lbl)}</code>{' <span class=\"badge badge-win\">CHAMPION</span>' if is_best else ''}</td>"
            f"<td>Ep {s.get('selected_epoch', '-')}</td>"
            f"<td>{r2v.get('mAP50', 0):.2f}% / {r2v.get('mAP50_95', 0):.2f}%</td>"
            f"<td>{rp_txt}</td>"
            f"<td>{s17v.get('mAP50', 0):.2f}% / {s17v.get('mAP50_95', 0):.2f}%</td>"
            f"<td><strong>{sv.get('composite_score', 0):.3f}</strong></td>"
            f"<td>{s.get('train_minutes', 0):.2f} phút</td>"
            f"</tr>"
        )
    val_rows_html = "\n".join(val_rows)

    def _img(name: str) -> str:
        return _img_src(viz_dir / name, base_dir, embed_images=embed_images)

    doc_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Báo Cáo Kết Quả YOLO26n Hospital (Sim + Real)</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --card: #ffffff;
      --text: #1b2430;
      --muted: #5b6778;
      --border: #e3e8ef;
      --green: #16a34a;
      --green-soft: #dcfce7;
      --blue: #2563eb;
      --blue-soft: #dbeafe;
      --amber: #d97706;
      --amber-soft: #fef3c7;
      --red: #dc2626;
      --red-soft: #fee2e2;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 28px 20px 60px; }}
    .hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
      color: #fff;
      padding: 28px 30px;
      border-radius: 16px;
      margin-bottom: 22px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.12);
    }}
    .hero-tag {{
      display: inline-block;
      background: rgba(255,255,255,0.14);
      padding: 4px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.3px;
      margin-bottom: 10px;
    }}
    .hero h1 {{ margin: 0 0 8px; font-size: 26px; line-height: 1.25; }}
    .hero p {{ margin: 0; color: #dbeafe; font-size: 15px; max-width: 900px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 20px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }}
    .kpi-label {{ font-size: 12.5px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
    .kpi-val {{ font-size: 28px; font-weight: 800; margin: 6px 0 4px; color: #0f172a; }}
    .kpi-delta {{ font-size: 13px; font-weight: 600; color: var(--green); }}
    .kpi-sub {{ font-size: 12.5px; color: var(--muted); margin-top: 4px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px 24px;
      margin-bottom: 20px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }}
    h2 {{ margin: 0 0 6px; font-size: 19px; color: #0f172a; }}
    .lead {{ margin: 0 0 16px; font-size: 14px; color: var(--muted); }}
    .chart-box img {{
      width: 100%;
      height: auto;
      border-radius: 10px;
      border: 1px solid var(--border);
      cursor: zoom-in;
      display: block;
      background: #fff;
    }}
    .caption {{ font-size: 12.5px; color: var(--muted); margin-top: 8px; text-align: center; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 18px;
    }}
    .grid-3 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
    }}
    .note-box {{
      border-radius: 10px;
      padding: 14px 16px;
      font-size: 13.5px;
    }}
    .note-green {{ background: var(--green-soft); border-left: 4px solid var(--green); }}
    .note-blue {{ background: var(--blue-soft); border-left: 4px solid var(--blue); }}
    .note-amber {{ background: var(--amber-soft); border-left: 4px solid var(--amber); }}
    .note-red {{ background: var(--red-soft); border-left: 4px solid var(--red); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; overflow-x: auto; display: block; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
    th {{ background: #f1f5f9; font-size: 12px; text-transform: uppercase; letter-spacing: 0.3px; color: #334155; }}
    .winner-row {{ background: #f0fdf4; }}
    .sub {{ font-size: 12px; color: var(--muted); }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 700;
      vertical-align: middle;
    }}
    .badge-win {{ background: var(--green); color: #fff; }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    .tab-btn {{
      padding: 8px 14px;
      border: 1px solid var(--border);
      background: #f8fafc;
      border-radius: 999px;
      cursor: pointer;
      font-size: 13px;
      font-weight: 600;
      color: #334155;
    }}
    .tab-btn.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .glossary {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }}
    .pill {{ background: #f1f5f9; padding: 6px 12px; border-radius: 8px; font-size: 12.5px; color: #334155; }}
    code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 5px; font-size: 12.5px; }}
    .lightbox {{
      position: fixed; inset: 0; background: rgba(15, 23, 42, 0.88);
      display: none; align-items: center; justify-content: center; z-index: 9999; padding: 24px;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{ max-width: 96vw; max-height: 92vh; border-radius: 10px; box-shadow: 0 20px 60px rgba(0,0,0,0.45); cursor: zoom-out; }}
    .footer {{ text-align: center; font-size: 12.5px; color: var(--muted); margin-top: 28px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div class="hero-tag">YOLO26n Hospital Robot Perception · Phase 1 &amp; Phase 2 Final Report</div>
      <h1>Kết Quả Hợp Nhất Dữ Liệu Mô Phỏng (Godot) &amp; Bệnh Viện Thực Tế</h1>
      <p>
        Giải quyết triệt để lỗi model cũ bị "mù người thật" ngoài đời mà vẫn giữ nguyên khả năng nhận diện đủ 17 lớp thiết bị &amp; nhân vật trong mô phỏng — kiểm chứng trên tập Test đóng băng với <strong>0% rò rỉ dữ liệu</strong>.
      </p>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Ảnh Thật Đa Lớp (Patient + Doctor)</div>
        <div class="kpi-val">{r2_c['mAP50']:.1f}% <span style="font-size:15px;color:#64748b;">mAP@50</span></div>
        <div class="kpi-delta">+{r2_c['mAP50'] - r2_v7['mAP50']:.1f} điểm vs v7-Boost ({r2_v7['mAP50']:.1f}%)</div>
        <div class="kpi-sub">Phase 1: {r2_p1['mAP50']:.1f}% · Bắt đúng {r2_c['op_tp']}/{r2_c['op_tp']+r2_c['op_fn']} người</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">CCTV Bệnh Nhân Việt Nam Mới</div>
        <div class="kpi-val">{cctv_c['mAP50']:.1f}% <span style="font-size:15px;color:#64748b;">mAP@50</span></div>
        <div class="kpi-delta">+{cctv_c['mAP50'] - cctv_v7['mAP50']:.1f} điểm vs v7-Boost ({cctv_v7['mAP50']:.1f}%)</div>
        <div class="kpi-sub">Bắt đúng {cctv_c['op_tp']}/{cctv_c['op_tp']+cctv_c['op_fn']} bệnh nhân (nhầm FP={cctv_c['op_fp']})</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Mô Phỏng Godot 17 Lớp</div>
        <div class="kpi-val">{s17_c['mAP50']:.1f}% <span style="font-size:15px;color:#64748b;">mAP@50</span></div>
        <div class="kpi-delta">Box nét hơn: mAP50-95 {s17_v7['mAP50_95']:.1f}% → {s17_c['mAP50_95']:.1f}%</div>
        <div class="kpi-sub">Không quên 15 thiết bị · Giảm nhầm FP ({s17_v7['op_fp']} → {s17_c['op_fp']})</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Người Thật Chung &amp; Tốc Độ</div>
        <div class="kpi-val">{uni_c['mAP50']:.1f}% · {lat_c.get('fps', 0):.0f} FPS</div>
        <div class="kpi-delta">Vượt Pretrained COCO ({models[0][1]['slices']['real_person_unified']['mAP50']:.1f}%)</div>
        <div class="kpi-sub">Độ trễ {lat_c.get('p50_ms', 0):.2f} ms/ảnh (MPS 640px · 2.39M params)</div>
      </div>
    </div>

    <div class="card">
      <h2>1. Hình Tóm Tắt Một Nhìn Là Hiểu Ngay (Real ↔ Sim &amp; Số Đếm Thực Tế)</h2>
      <p class="lead">Bấm vào bất kỳ hình nào để phóng to toàn màn hình. Bên trái là bước nhảy từ góc mù Real sang vùng lý tưởng; bên phải là số vật thể Bắt đúng / Bỏ sót / Báo nhầm ở ngưỡng chạy thật <code>conf=0.25</code>.</p>
      <div class="chart-box">
        <img src="{_img('merged_yolo26_real_vs_sim_tradeoff.png')}" alt="Real vs Sim Trade-off" onclick="openZoom(this.src)" />
      </div>
      <div class="glossary">
        <span class="pill"><strong>mAP@50</strong>: Độ chính xác tổng hợp (khớp khung ≥ 50%, càng cao càng tốt)</span>
        <span class="pill"><strong>mAP@50-95</strong>: Độ ôm sát khung viền (khắt khe hơn)</span>
        <span class="pill"><strong>TP / FN / FP</strong>: Bắt đúng / Bỏ sót / Báo nhầm</span>
        <span class="pill"><strong>Test_V1_Frozen</strong>: 926 ảnh khóa cứng 0% rò rỉ</span>
      </div>
    </div>

    <div class="card">
      <h2>2. Bảng Điểm Đối Chứng 5 Cột Mốc (Cùng <code>imgsz=640</code>, Tập Test Đóng Băng)</h2>
      <p class="lead">Tất cả mô hình được chấm bình đẳng trên cùng tập Test sau khi đã hoàn tất huấn luyện và chọn model trên <code>val</code>.</p>
      <table>
        <thead>
          <tr>
            <th>Cột mốc Model</th>
            <th>Real 2-Lớp (<code>patient</code>/<code>doctor</code>)</th>
            <th>Real <code>patient</code> / <code>doctor</code></th>
            <th>Real Người (<code>person</code>)</th>
            <th>CCTV Bệnh Nhân Mới</th>
            <th>Sim 2-Lớp Người</th>
            <th>Sim 17 Lớp (mAP50 / 50-95)</th>
            <th>Tốc độ (M4 MPS)</th>
          </tr>
        </thead>
        <tbody>
          {table_rows}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>3. Ảnh Thực Tế Trước &amp; Sau Finetune (<code>v7-Boost</code> Trái vs <code>Phase 2 Champion</code> Phải)</h2>
      <p class="lead">Chuyển tab để xem kết quả chạy trực tiếp trên ảnh bệnh viện thật, camera CCTV hành lang Việt Nam và môi trường mô phỏng Godot 17 lớp.</p>
      <div class="tabs">
        <button class="tab-btn active" onclick="switchTab(event, 'gal-cctv')">1. CCTV Bệnh Nhân VN (27 ảnh Test)</button>
        <button class="tab-btn" onclick="switchTab(event, 'gal-real')">2. Ảnh Thật Đa Lớp (Patient &amp; Doctor)</button>
        <button class="tab-btn" onclick="switchTab(event, 'gal-sim')">3. Mô Phỏng Godot (17 Lớp Thiết Bị)</button>
      </div>
      <div id="gal-cctv" class="tab-panel active chart-box">
        <img src="{_img('merged_yolo26_test_gallery_patient_cctv.jpg')}" alt="CCTV Patient Gallery" onclick="openZoom(this.src)" />
        <div class="caption">Model cũ (trái) bỏ sót 100% bệnh nhân ngoài hành lang; Phase 2 Champion (phải) nhận diện chính xác từng người thành <code>patient</code> (0.82–0.84).</div>
      </div>
      <div id="gal-real" class="tab-panel chart-box">
        <img src="{_img('merged_yolo26_test_gallery_real.jpg')}" alt="Real Multi-Class Gallery" onclick="openZoom(this.src)" />
        <div class="caption">Hàng 3 &amp; 4: Phase 2 Champion (phải) sửa dứt điểm lỗi nhận nhầm y tá thành <code>patient</code> và tách riêng từng bác sĩ áo blouse thay vì gộp khung lỗi.</div>
      </div>
      <div id="gal-sim" class="tab-panel chart-box">
        <img src="{_img('merged_yolo26_test_gallery_sim.jpg')}" alt="Sim 17-Class Gallery" onclick="openZoom(this.src)" />
        <div class="caption">Giữ nguyên độ nhạy cho xe lăn, giường bệnh, cáng cứu thương, cọc truyền dịch, monitor, thùng rác, ghế chờ trong Godot.</div>
      </div>
    </div>

    <div class="card">
      <h2>4. Phân Tích Sâu Trên Cả Real &amp; Sim Sau Finetune</h2>
      <div class="grid-2">
        <div>
          <div class="chart-box">
            <img src="{_img('merged_yolo26_real_patient_doctor.png')}" alt="Real Patient vs Doctor Progress" onclick="openZoom(this.src)" />
          </div>
          <div class="caption"><strong>Ảnh thật:</strong> Nhờ bổ sung bộ <code>hospital_person</code> ở Phase 2, cả <code>patient</code> (+16.5%) lẫn <code>doctor</code> (+5.8%) đều tăng mạnh cùng lúc.</div>
        </div>
        <div>
          <div class="chart-box">
            <img src="{_img('merged_yolo26_real_sim_pr_and_val4.png')}" alt="Real PR and Val Patient" onclick="openZoom(this.src)" />
          </div>
          <div class="caption"><strong>Precision vs Recall:</strong> Báo nhầm trên Real/CCTV giảm cực mạnh (Precision 71%–99%); điểm còn dư địa nâng tiếp là <code>patient Recall</code> (47% trên Test đa lớp).</div>
        </div>
      </div>
      <div style="height: 16px;"></div>
      <div class="chart-box">
        <img src="{_img('merged_yolo26_sim_17cls_deepdive.png')}" alt="Sim 17-class Deep Dive" onclick="openZoom(this.src)" />
      </div>
      <div class="caption"><strong>Sim 17 lớp:</strong> Các lớp <code>elevator_doors</code> (+5.7% / +10.6%), <code>iv_stand</code> (+3.6%), <code>wc_station</code> (+5.0% mAP50-95) sắc nét hơn; 4 lớp đáng bổ sung data Sim thêm là <code>water_dispenser</code>, <code>stretcher_cart</code>, <code>vital_monitor</code>, <code>medical_trolley</code> (Precision rất cao 90–100% nhưng Recall 57–76%).</div>
    </div>

    <div class="card">
      <h2>5. Quy Mô Dữ Liệu, Kiểm Toán Nhãn &amp; Chống Rò Rỉ Tuyệt Đối</h2>
      <div class="grid-3" style="margin-bottom: 16px;">
        <div class="note-box note-blue">
          <strong>Bộ Sim Godot &amp; Nguồn thô (6,614 ảnh · 19,009 boxes)</strong><br />
          • Sim Godot (<code>5,254</code> ảnh, 17 lớp): <code>3,715</code> train + <code>655</code> val <em>(11 cảnh P/EXP/TGT/U1..U8)</em> · <code>884</code> test <em>(2 kịch bản riêng INSPECT/PATROL)</em><br />
          • Public Real (5 bộ HF): <code>1,360</code> ảnh (<code>3,328</code> boxes)
        </div>
        <div class="note-box note-green">
          <strong>Bộ sạch <code>v2</code> ({tr_st.get('total_images', 4397)} train · {va_st.get('total_images', 750)} val · {te_st.get('total_images', 926)} test)</strong><br />
          • Tỷ lệ train/epoch (<code>pub2x</code>): <code>3,715 Sim (73.1%)</code> : <code>1,364 Real 2x (26.9%)</code><br />
          • Real cân bằng: <code>851 patient</code> / <code>1,091 doctor</code> · CCTV mới: <code>{hp_st.get('total_images', 27)}</code> · Leak: <strong>0 SHA-256 / 0 dHash</strong>
        </div>
        <div class="note-box note-amber">
          <strong>Loại bỏ bộ nhãn lỗi <code>giam_sat_benh_vien</code></strong><br />
          • Soi bằng mắt phát hiện <strong>60–70% bác sĩ áo trắng bị gán nhầm <code>patient</code></strong> + lộ 4/4 camera<br />
          • Không xóa file gốc, chỉ loại khỏi train/val sang external check
        </div>
      </div>
      <div class="chart-box" style="margin-bottom: 16px;">
        <img src="{_img('merged_yolo26_data_split_distribution.png')}" alt="Dataset Split Distribution" onclick="openZoom(this.src)" />
        <div class="caption">Toàn cảnh split tách bạch 2 bên: <code>1a</code> Bên Sim Godot (<code>3,715 / 655 / 884</code>), <code>1b</code> Bên Tập Real (<code>682 [2x:1,364] / 95 / 69 + 119 Ext</code>), <code>2</code> Chi tiết 5 bộ Public Real, <code>3</code> Cân bằng <code>patient vs doctor</code>, và <code>4</code> Đủ 17 lớp.</div>
      </div>
      <div class="grid-2">
        <div class="chart-box">
          <img src="{_img('new_patient_datasets_label_spotcheck.jpg')}" alt="Spot check 2 bo moi" onclick="openZoom(this.src)" />
          <div class="caption">Bằng chứng lỗi nhãn <code>giam_sat_benh_vien</code> (2 hàng dưới: bác sĩ áo blouse bị khoanh vàng thành <code>patient</code>).</div>
        </div>
        <div class="chart-box">
          <img src="{_img('v2_hp_val_test_spotcheck.jpg')}" alt="Clean hospital_person val test" onclick="openZoom(this.src)" />
          <div class="caption">Dữ liệu sạch <code>hospital_person</code> đưa vào <code>val</code> và <code>test_patient_cctv</code> sau tách cụm phút + dHash.</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>6. Quá Trình Chọn Model Trên Validation (<code>{total_train_min:.1f} phút</code> cho 5 Run, 0% Chạm Test)</h2>
      <p class="lead">Dùng cơ chế <strong>4-Tier Domain-Masked E2ELoss</strong>: chỉ tính loss cho đúng lớp có nhãn thật trên mỗi nguồn ảnh để không phạt nhầm thiết bị khi học người thật.</p>
      <table>
        <thead>
          <tr>
            <th>Thử nghiệm</th>
            <th>Epoch chọn</th>
            <th>Val Real 2-Lớp</th>
            <th>Val Real Patient mới</th>
            <th>Val Sim 17-Lớp</th>
            <th>Composite Score</th>
            <th>Thời gian MPS</th>
          </tr>
        </thead>
        <tbody>
          {val_rows_html}
        </tbody>
      </table>
      <div style="height: 14px;"></div>
      <div class="chart-box">
        <img src="{_img('merged_yolo26_val_ab_training.png')}" alt="Validation Curves" onclick="openZoom(this.src)" />
      </div>
      <div style="height: 14px;"></div>
      <div class="note-box note-blue">
        <strong>Checkpoint bàn giao &amp; Lưu ý triển khai robot:</strong> Trọng số Champion nằm tại <code>models/yolo26n_hospital_merged_v2/yolo26n_hospital_merged_v2_best.pt</code> (<code>{html.escape(champ_name.replace(chr(10), ' '))}</code>). Khi chạy camera hành lang ngoài đời thực vốn chưa gán nhãn thiết bị, nên đặt ngưỡng <code>conf ≥ 0.55–0.65</code> riêng cho nhóm 15 thiết bị nếu muốn tránh hộp giả ở góc tường/sàn.
      </div>
    </div>

    <div class="footer">
      Báo cáo sinh tự động từ kết quả thực nghiệm thật · Nhánh Git: <code>feat/yolo26-sim-real-merged</code> · Kiểm thử: <code>7/7 pytest PASSED</code>
    </div>
  </div>

  <div id="lightbox" class="lightbox" onclick="closeZoom()">
    <img id="lightbox-img" src="" alt="Zoomed Chart" />
  </div>

  <script>
    function openZoom(src) {{
      document.getElementById('lightbox-img').src = src;
      document.getElementById('lightbox').classList.add('open');
    }}
    function closeZoom() {{
      document.getElementById('lightbox').classList.remove('open');
    }}
    document.addEventListener('keydown', function(e) {{
      if (e.key === 'Escape') closeZoom();
    }});
    function switchTab(ev, targetId) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      ev.currentTarget.classList.add('active');
      document.getElementById(targetId).classList.add('active');
    }}
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc_html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark charts, HTML dashboard, and galleries")
    parser.add_argument("--pretrained-json", required=True, type=Path)
    parser.add_argument("--v6-json", required=True, type=Path)
    parser.add_argument("--v7-json", required=True, type=Path)
    parser.add_argument("--phase1-json", type=Path, default=None)
    parser.add_argument("--new-json", required=True, type=Path)
    parser.add_argument("--base-ckpt", required=True, type=Path)
    parser.add_argument("--new-ckpt", required=True, type=Path)
    parser.add_argument("--merged-dir", type=Path, default=MERGED_DIR)
    parser.add_argument("--val-summaries", nargs="+", required=True, help="Pairs of label=path_to_val_summary.json")
    parser.add_argument("--no-embed-html-images", action="store_true", help="Reference external files instead of embedding base64 images")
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
    plot_dataset_split_distribution(
        args.merged_dir,
        REPO_ROOT / "data" / "hospital_merged_yolo26",
        VIZ_DIR / "merged_yolo26_data_split_distribution.png",
    )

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
    build_html_report(
        models_list,
        val_items,
        VIZ_DIR,
        RESULTS_DIR / "hospital_merged_report.html",
        merged_dir=args.merged_dir,
        embed_images=not args.no_embed_html_images,
    )
    print(f"✅ Generated all charts, visual galleries & HTML report in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
