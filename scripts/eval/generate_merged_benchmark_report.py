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
    ax.set_title("Chi Tiết 17 Lớp Trên Tập Sim Test: Kiểm Tra Chống Quên Thiết Bị", fontsize=12, fontweight="bold", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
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
