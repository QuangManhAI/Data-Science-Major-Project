#!/usr/bin/env python3
"""Dual-Audience 20-Chart Visualization, Gallery & Report Suite for YOLO26n v3 (Clean Sim+Real).

Generates 20 figures from `training_telemetry.jsonl`, `val_selection_summary.json`,
`val_threshold_calibration.json`, `dataset_audit_report.json`, and `v3_coco_clean_test_640.json`:
  - Tier A (01..08): Zero-context / executive storytelling charts & multi-model before/after galleries
  - Tier B (09..20): Exhaustive ML/DL diagnostics from every Train, Val & Single-Shot Test log
  - Self-contained offline HTML dashboard (base64-embedded images) + Markdown summary
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
VIZ_V3_DIR = RESULTS_DIR / "visualizations_v3"

CLASS_NAMES_17 = [
    "patient", "doctor", "wheelchair", "queue_kiosk", "reception_counter",
    "sanitizer_stand", "pccc_station", "medical_waste_bin", "water_dispenser",
    "wc_station", "elevator_doors", "hospital_bed", "stretcher_cart",
    "iv_stand", "medical_trolley", "vital_monitor", "hospital_chair",
]

# Ordered catalog consumed by notebook & HTML dashboard so ALL 20 figures are displayed with captions
V3_FIGURE_CATALOG: list[tuple[str, str, str, str]] = [
    # (tier, filename, short_title, plain_vietnamese_explanation)
    ("A", "01_story_what_changed_infographic.png", "01. Toàn Cảnh: Vì Sao Làm Lại & Kết Quả Đạt Được",
     "Tóm tắt ngắn gọn cho người chưa biết gì về dự án: các lỗi cấu trúc ở bản cũ (E4/E5), 6 bản vá gốc ở bản mới và biểu đồ đối chứng tổng quan."),
    ("A", "02_data_recipe_and_quarantine.png", "02. Công Thức Dữ Liệu Sạch v3 & Cách Ly Dữ Liệu Nhiễu",
     "AI học trên bao nhiêu ảnh Sim 3D vs ảnh Bệnh viện thật sạch, nguồn nào bị cách ly làm test ngoài, và bảo chứng 0% trùng lặp / 0% rò rỉ tập thi."),
    ("A", "03_layperson_accuracy_scorecard.png", "03. Bảng Điểm 100 Mục Tiêu (Bắt Đúng / Sót / Báo Nhầm)",
     "Diễn giải trực quan theo tỷ lệ trên 100 vật thể có thật qua 5 tình huống: Bệnh viện thật (17 lớp & 2 lớp), Mô phỏng 3D, Camera hành lang VN và Camera phòng khám."),
    ("A", "04_training_journey_plain_story.png", "04. Câu Chuyện Hành Trình Học 2 Giai Đoạn & Tự Dừng Đúng Lúc",
     "Cho thấy rõ Giai đoạn 1 (khóa nền COCO để học 15 thiết bị mới không sốc) → Giai đoạn 2 (mở khóa tinh chỉnh nhẹ) → Đạt đỉnh → Tự dừng bằng Early Stop trên tập Val."),
    ("A", "05_layperson_real_vs_sim_tradeoff.png", "05. Bản Đồ 'Không Đánh Đổi' (Người Thật ↔ 17 Thiết Bị Mô Phỏng)",
     "Mỗi thế hệ model tiến dần về góc trên-phải lý tưởng (giỏi cả người thật lẫn 17 thiết bị mô phỏng), kèm số hộp Bắt đúng / Bỏ sót / Báo nhầm thực tế."),
    ("A", "06_gallery_real_before_after.jpg", "06. Ảnh Đối Chứng Thực Tế: Bệnh Viện Thật (Test_V1_Frozen)",
     "So sánh trực tiếp khung hình đoán của COCO gốc, v7-Boost, E4 cũ và bản v3 mới trên ảnh bệnh viện thực tế."),
    ("A", "07_gallery_cctv_before_after.jpg", "07. Ảnh Đối Chứng Thực Tế: Camera Hành Lang CCTV Việt Nam (Zero-Shot)",
     "Kiểm tra năng lực nhìn người thật ở góc camera hành lang Việt Nam mà bản v3 chưa từng học trong tập Train."),
    ("A", "08_gallery_sim_before_after.jpg", "08. Ảnh Đối Chứng Thực Tế: Mô Phỏng Godot 17 Lớp Thiết Bị",
     "Kiểm chứng khả năng nhận diện đủ 17 lớp người & thiết bị y tế trong môi trường robot mô phỏng Godot."),
    ("B", "09_train_loss_and_e2e_dynamics.png", "09. Động Lực Loss, Generalization Gap, E2E o2m/o2o & Domain BCE",
     "Phân tích sâu: Train vs Val Box/Cls/L1 loss, khoảng cách Val−Train (chỉ báo overfit), phân rã nhánh YOLO26 one2many/one2one và tỷ lệ Domain BCE Sim vs Real."),
    ("B", "10_optimization_backbone_protection.png", "10. Kiểm Toán Bảo Vệ Backbone COCO (Chống Catastrophic Forgetting)",
     "Theo dõi Differential LR (Backbone vs Head), Pre-Clip Gradient L2 (Backbone vs Head + Clip Rate), bước nhảy ΔWeight và độ trượt Backbone Drift khỏi COCO so với Val Person Unified."),
    ("B", "11_val_trajectory_and_early_stop.png", "11. Quỹ Đạo Validation Đa Lát Cắt & Bộ Đếm Early Stop (0% Rò Rỉ Test)",
     "Diễn biến từng epoch của Patient/Doctor/Person Unified/All-17 F1/Sim 17-Cls, Composite Score (Real vs Sim), Equipment FPs, Cross-class Swaps và Patience Counter."),
    ("B", "12_val_diagnostics_over_epochs.png", "12. Chẩn Đoán Sâu Trên Tập Val Qua Từng Epoch (Taxonomy, Scale, ECE, Conf)",
     "Theo dõi Error Taxonomy (TP/Loc/Swap/Equip Halluc/BG FP/FN), Recall theo kích thước vật (S/M/L), sai số hiệu chỉnh ECE và phân tách điểm tự tin TP vs FP qua từng epoch."),
    ("B", "13_sim_17cls_epoch_heatmap.png", "13. Heatmap Hội Tụ Cả 17 Lớp Thiết Bị & Người Trên Val Sim",
     "Nhìn toàn bộ 17 lớp qua tất cả các epoch: lớp nào học nhanh ngay Stage 1, lớp nào bứt phá ở Stage 2 và lớp nào cần chú ý."),
    ("B", "14_test_milestone_comparison.png", "14. Đối Chứng Single-Shot Test Công Bằng Qua Tất Cả Cột Mốc",
     "So sánh chuẩn trên Test_V1_Frozen (không cắt PR-curve!), kèm chú thích minh bạch phạm vi dữ liệu cho External CCTV (In-domain vs Zero-shot) và Real All-17."),
    ("B", "15_test_sim_17cls_per_class_delta.png", "15. Soi Sâu 17 Lớp Trên Sim Test & Bảng Chênh Lệch (Delta) So Với E4",
     "Xếp hạng mAP@50, mAP@50-95, Precision, Recall của đủ 17 lớp và đồ thị xanh/đỏ thể hiện lớp nào v3 thắng hay thua E4."),
    ("B", "16_test_real_patient_doctor_deepdive.png", "16. Soi Sâu Người Thật (Patient / Doctor / Person Unified), Calibration & CCTV Ngoài",
     "Đánh giá chi tiết phân biệt Bệnh nhân vs Bác sĩ, tác động thực tế của ngưỡng equip_conf (raw 0.25 vs calibrated) và 2 tập CCTV zero-shot (hospital_person & giam_sat)."),
    ("B", "17_confusion_matrices_and_error_taxonomy.png", "17. Ma Trận Nhầm Lẫn 18×18 & Phân Loại Lỗi (Error Taxonomy)",
     "Ma trận nhầm lẫn chuẩn hóa của 17 lớp + Background trên Sim Test và phân bổ tỷ trọng 6 loại kết quả/lỗi giữa Real Test và Sim Test."),
    ("B", "18_pr_f1_iou_size_calibration.png", "18. PR Curves, Confidence/Calibration Sweep, IoU Sweep, Scale S/M/L & ECE",
     "6 biểu đồ chẩn đoán chuẩn bài báo: đường PR, quét ngưỡng conf + đường Val calibration, độ chính xác định vị theo IoU 0.50→0.95, Recall S/M/L, Reliability ECE và Histogram TP/FP."),
    ("B", "19_worst_failure_images_audit.png", "19. Kiểm Toán Phân Bố Lỗi Theo Ảnh & Top-10 Ảnh Sai Nhiều Nhất",
     "Phân bố số lỗi trên mỗi ảnh (tỷ lệ ảnh 0 lỗi hoàn hảo) và danh sách Top-10 ảnh có nhiều FN/FP nhất ở Real Test và Sim Test để soi nguyên nhân cụ thể."),
    ("B", "20_system_latency_and_hardware.png", "20. Tài Nguyên Phần Cứng, Tốc Độ Train/Inference & Đối Chiếu PyTorch ↔ ONNX",
     "Thời lượng Train/Val từng epoch, mức tiêu thụ VRAM/RAM, tốc độ suy luận P50/P95/FPS (GPU vs CPU vs ONNX) và kiểm chứng sai lệch độ chính xác PyTorch vs ONNX."),
]


def _configure_fonts() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial Unicode MS", "Helvetica Neue", "Liberation Sans", "Arial"],
            "font.size": 10,
            "axes.edgecolor": "#CBD5E1",
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=170)
    plt.close(fig)


def _stage1_end_epoch(telemetry: list[dict[str, Any]], run_summary: dict[str, Any]) -> int:
    hp_frz = int(run_summary.get("hyperparams", {}).get("backbone_freeze_epochs", 0) or 0)
    if hp_frz > 0:
        return hp_frz
    frozen_eps = [r["epoch"] for r in telemetry if r.get("backbone_frozen")]
    return max(frozen_eps) if frozen_eps else 0


# ==============================================================================
# TIER A: ZERO-CONTEXT / LAYPERSON STORYTELLING CHARTS (01..08)
# ==============================================================================


def plot_01_story_what_changed(
    models: list[tuple[str, dict[str, Any]]],
    run_summary: dict[str, Any],
    out_path: Path,
) -> None:
    """01: Plain-language infographic comparing old broken models vs clean protected v3."""
    _configure_fonts()
    fig = plt.figure(figsize=(17.0, 9.4), dpi=170)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.25], hspace=0.35, wspace=0.20)

    ax_prob = fig.add_subplot(gs[0, 0])
    ax_prob.axis("off")
    ax_prob.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_prob.transAxes, fc="#FEF2F2", ec="#DC2626", lw=2))
    ax_prob.text(
        0.04, 0.92, "1. CÁC LỖI CẤU TRÚC Ở BẢN CŨ (E4 & E5 ĐẦU TIÊN)",
        fontsize=12.0, fontweight="bold", color="#991B1B", va="top", transform=ax_prob.transAxes,
    )
    prob_lines = [
        "• E4 (v2): Khởi tạo từ v7-Boost (mù người thật 22.4%); lẫn nhãn hospital_person,",
        "  doctor_v2, 95 polygon cắt cụt, ảo giác thiết bị trên ảnh thật, checkpoint 26.1 MB.",
        "• E5 (v3 đầu tiên): Dính lỗi AdamW warmup_bias_lr=0.1 (gấp 100× lr0 → sốc grad 2650),",
        "  không khóa backbone COCO + cls=1.2 làm quên khả năng nhìn người CCTV (giam_sat 8.4%).",
        "• Lặp cứng 4×/3× trên 414 ảnh Real + tắt sạch erasing/scale → overfit nặng lớp patient.",
        "• Bug evaluator cắt --equip-conf=0.55 TRƯỚC ap_per_class → tụt giả Sim mAP@50 về 72.2%.",
    ]
    ax_prob.text(0.04, 0.77, "\n".join(prob_lines), fontsize=9.3, color="#374151", va="top", linespacing=1.45, transform=ax_prob.transAxes)

    hp = run_summary.get("hyperparams", {})
    frz = hp.get("backbone_freeze_epochs", 10)
    dlr = hp.get("backbone_lr_mult", 0.2)
    pat = hp.get("patience", 15)

    ax_fix = fig.add_subplot(gs[0, 1])
    ax_fix.axis("off")
    ax_fix.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_fix.transAxes, fc="#F0FDF4", ec="#16A34A", lw=2))
    ax_fix.text(
        0.04, 0.92, "2. 6 BẢN VÁ TRIỆT ĐỂ Ở BẢN V3 SẠCH & BẢO VỆ COCO",
        fontsize=12.0, fontweight="bold", color="#166534", va="top", transform=ax_fix.transAxes,
    )
    fix_lines = [
        f"• Huấn luyện 2 giai đoạn từ YOLO26n COCO gốc: Khóa backbone {frz} ep đầu (Stage 1),",
        f"  sau đó mở khóa với Differential LR ({dlr}× cho backbone) + fix warmup_bias_lr=0.0.",
        "• Semantic Init chỉ copy COCO person → patient/doctor (bỏ bed/chair để dập ảo giác FP).",
        "• Loss gain chuẩn (box=7.5, cls=0.5, dfl=1.5), bật erasing=0.25, scale=0.6 & lặp nhẹ 2×.",
        f"• Tối đa 100 epoch + Early Stop strictly trên Val (patience={pat}, bảo vệ cả person_unified).",
        "• Sửa dứt điểm bug evaluator (PR-curve full conf>=0.001, equip_conf chỉ áp ở operating point).",
    ]
    ax_fix.text(0.04, 0.77, "\n".join(fix_lines), fontsize=9.3, color="#1F2937", va="top", linespacing=1.45, transform=ax_fix.transAxes)

    ax_bar = fig.add_subplot(gs[1, :])
    labels = [lbl.replace("\n", " ") for lbl, _ in models]
    x = np.arange(len(labels))
    w = 0.20

    r2 = [m["slices"]["real_2class"]["mAP50"] for _, m in models]
    r17_p = [m["slices"].get("real_all17_unfiltered", m["slices"]["real_2class"])["op_precision"] for _, m in models]
    uni = [m["slices"]["real_person_unified"]["mAP50"] for _, m in models]
    s17 = [m["slices"]["sim_17class_custom"]["mAP50"] for _, m in models]

    bars_cfg = [
        (-1.5 * w, r2, "Phân biệt Bệnh nhân / Bác sĩ thật (mAP50 %)", "#2563EB"),
        (-0.5 * w, r17_p, "Độ tin cậy không báo nhầm trên ảnh thật (P %)", "#16A34A"),
        (0.5 * w, uni, "Nhận diện con người nói chung ngoài đời (%)", "#D97706"),
        (1.5 * w, s17, "Giữ trí nhớ 17 lớp thiết bị mô phỏng (mAP50 %)", "#7C3AED"),
    ]
    for dx, vals, title, col in bars_cfg:
        bs = ax_bar.bar(x + dx, vals, width=w, label=title, color=col)
        for b in bs:
            h = b.get_height()
            ax_bar.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=9.6, fontweight="bold")
    ax_bar.set_ylim(0, 116)
    ax_bar.set_ylabel("Điểm hiệu năng (%) — Càng cao càng tốt")
    ax_bar.set_title("3. KẾT QUẢ TỔNG QUAN TRƯỚC & SAU KHI SỬA TRIỆT ĐỂ TỪ YOLO26n GỐC", fontsize=12, fontweight="bold", pad=10)
    ax_bar.legend(loc="upper left", ncol=2, fontsize=8.6, frameon=True)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    fig.suptitle("Tóm Tắt Cho Người Mới: Vì Sao Phải Làm Lại, Đã Vá Gì & Thành Quả Đạt Được", fontsize=14, fontweight="bold", y=0.98)
    _save_fig(fig, out_path)


def plot_02_data_recipe_and_quarantine(audit: dict[str, Any], out_path: Path) -> None:
    """02: Clean dataset recipe showing Sim vs Clean Real vs Quarantined noisy sets."""
    _configure_fonts()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), dpi=170)
    fig.patch.set_facecolor("white")

    splits = audit.get("splits", {})
    tr = splits.get("train", {})
    va = splits.get("val", {})
    te = splits.get("test", {})
    ext_hp = splits.get("test_hospital_person_cctv_external", {})
    ext_gs = splits.get("test_giam_sat_cctv_external", {})

    ax = axes[0]
    cats = ["Học\n(Train)", "Chấm & Dừng\n(Val)", "Thi cuối kỳ\n(Test khóa)", "Kiểm tra\nCCTV ngoài"]
    sim_vals = [tr.get("sim_images", 0), va.get("sim_images", 0), te.get("sim_images", 0), 0]
    pub_vals = [
        tr.get("pub_images", 0),
        va.get("pub_images", 0),
        te.get("pub_images", 0),
        ext_hp.get("total_images", 0) + ext_gs.get("total_images", 0),
    ]
    x = np.arange(len(cats))
    ax.bar(x, sim_vals, width=0.55, color="#3B82F6", label="Ảnh mô phỏng 3D (17 lớp)")
    ax.bar(x, pub_vals, bottom=sim_vals, width=0.55, color="#F59E0B", label="Ảnh bệnh viện thật (Sạch / External)")
    for i, (sv, pv) in enumerate(zip(sim_vals, pub_vals)):
        ax.text(i, sv + pv + 70, f"{sv+pv:,}\n(Sim:{sv} | Real:{pv})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.0)
    ax.set_ylim(0, max(100, max(s + p for s, p in zip(sim_vals, pub_vals)) * 1.25))
    ax.set_ylabel("Số lượng ảnh")
    ax.set_title("1. AI Đã Học & Thi Trên Bao Nhiêu Ảnh?", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    sources = ["hospital2\n(Ảnh thật sạch)", "patient_doctor\n(Lọc nhiễu .rf.)", "doctor_v2\n(LOẠI khỏi train)", "hospital_person\n(Chuyển Ext)", "giam_sat\n(Fix 95 poly→Ext)"]
    clean_core = [407, 94, 0, 0, 0]
    quarantined = [0, 0, 0, ext_hp.get("total_images", 226), ext_gs.get("total_images", 119)]
    dropped = [9, 100, 313, 0, 0]
    x2 = np.arange(len(sources))
    ax2.bar(x2, clean_core, width=0.55, color="#16A34A", label="Giữ để train/val/test 2-lớp")
    ax2.bar(x2, quarantined, bottom=clean_core, width=0.55, color="#8B5CF6", label="Cô lập làm External CCTV Test")
    ax2.bar(x2, dropped, bottom=np.array(clean_core) + np.array(quarantined), width=0.55, color="#EF4444", label="Loại bỏ (nhiễu muối-tiêu / sai nhãn)")
    for i in range(len(sources)):
        tot = clean_core[i] + quarantined[i] + dropped[i]
        ax2.text(i, tot + 10, f"{tot}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sources, fontsize=8.2)
    ax2.set_ylim(0, 620)
    ax2.set_ylabel("Số ảnh Public")
    ax2.set_title("2. Làm Sạch 5 Nguồn Ảnh Thật (Không Học Rác)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax3 = axes[2]
    ax3.axis("off")
    ax3.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax3.transAxes, fc="#F8FAFC", ec="#CBD5E1", lw=1.8))
    clean_st = audit.get("cleaning_stats", {})
    sha_sum = sum(audit.get("sha256_overlaps", {}).values())
    dhash_leaks = len(audit.get("cross_split_dhash_leaks", []))
    notes = [
        "3. BẢO CHỨNG DỮ LIỆU SẠCH V3",
        "",
        f"• Trùng lặp file giữa Train/Val/Test (SHA-256): {sha_sum}",
        f"• Ảnh na ná lọt lưới (dHash ≤ 8): {dhash_leaks}",
        f"• Nhãn đa giác polygon được sửa thành hộp: {clean_st.get('polygons_converted', 95)}",
        f"• Hộp vẽ đè trùng lặp bị xóa: {clean_st.get('duplicate_boxes_removed', 2)}",
        "• Bộ doctor_v2 (sót nhãn điều dưỡng): ĐÃ LOẠI",
        "• Bộ hospital_person & giam_sat: ĐƯA RA TEST NGOÀI",
        "• Oversampling cân bằng nhẹ: 2× patient, 1× doctor",
        "• Tập Test_V1_Frozen (926 ảnh): KHÓA CỨNG 100%",
        f"• Trạng thái kiểm toán: {'ĐẠT (PASS)' if audit.get('audit_passed') else 'LỖI'}",
    ]
    ax3.text(0.06, 0.94, "\n".join(notes), va="top", fontsize=9.3, color="#1E293B", linespacing=1.48, transform=ax3.transAxes)

    fig.suptitle("Công Thức Dữ Liệu Thống Nhất v3: Sạch Nhãn · Không Trùng Lặp · Không Rò Rỉ Tập Thi", fontsize=13.5, fontweight="bold", y=1.01)
    _save_fig(fig, out_path)


def plot_03_layperson_scorecard(new_m: dict[str, Any], out_path: Path) -> None:
    """03: Intuitive 'Out of 100 targets' scorecard for non-technical readers."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(14.5, 5.8), dpi=170)
    fig.patch.set_facecolor("white")

    sl = new_m["slices"]
    r17 = sl.get("real_all17_unfiltered", sl["real_2class"])
    r2 = sl["real_2class"]
    s17 = sl["sim_17class_custom"]
    ext_hp = sl.get("ext_hospital_person_person_unified")
    ext_gs = sl.get("ext_giam_sat_person_unified")
    eq_c = new_m.get("equip_conf_override") or new_m.get("op_conf", 0.25)

    rows = [
        ("1. Ảnh Bệnh Viện Thật (Bệnh nhân + Bác sĩ, đủ 17 lớp)", r17["op_tp"], r17["op_fn"], r17["op_fp"]),
        ("2. Phân loại Người Thật 2-lớp (Chỉ xét Patient/Doctor)", r2["op_tp"], r2["op_fn"], r2["op_fp"]),
        ("3. Mô Phỏng Godot (Cả 17 lớp người & thiết bị y tế)", s17["op_tp"], s17["op_fn"], s17["op_fp"]),
    ]
    if ext_hp:
        rows.append(("4. Camera Hành Lang VN (hospital_person — zero-shot)", ext_hp["op_tp"], ext_hp["op_fn"], ext_hp["op_fp"]))
    if ext_gs:
        rows.append(("5. Camera Phòng Khám (giam_sat — zero-shot, fixed poly)", ext_gs["op_tp"], ext_gs["op_fn"], ext_gs["op_fp"]))

    y = np.arange(len(rows))[::-1]
    tp_pcts, fn_pcts, meta = [], [], []
    for _, tp, fn, fp in rows:
        tot = max(1, tp + fn)
        tp_pcts.append(tp / tot * 100.0)
        fn_pcts.append(fn / tot * 100.0)
        prec = tp / max(1, tp + fp) * 100.0
        meta.append(f"Đúng {tp}/{tot} ({tp/tot*100:.1f}%) · Sót {fn} · Nhầm {fp} (P={prec:.1f}%)")

    ax.barh(y, tp_pcts, height=0.55, color="#16A34A", label="Bắt đúng mục tiêu (Recall %)")
    ax.barh(y, fn_pcts, left=tp_pcts, height=0.55, color="#FCA5A5", label="Bị bỏ sót (Missed %)")
    for yp, txt in zip(y, meta):
        ax.text(102, yp, txt, va="center", ha="left", fontsize=9.0, fontweight="bold", color="#1E293B")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.4, fontweight="bold")
    ax.set_xlim(0, 178)
    ax.set_xlabel(f"Tỷ lệ trên 100% vật thể có thật (person_conf={new_m.get('op_conf', 0.25)}, equip_conf={eq_c})")
    ax.set_title("Bảng Điểm Dễ Hiểu: Trong 100 Vật Thể Thật, Robot Nhìn Đúng Bao Nhiêu?", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.14), ncol=2, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save_fig(fig, out_path)


def plot_04_training_journey_plain_story(telemetry: list[dict[str, Any]], run_summary: dict[str, Any], out_path: Path) -> None:
    """04: Plain-language annotated 2-stage training journey showing freeze warmup, peak, and auto early stop."""
    _configure_fonts()
    if not telemetry:
        return
    fig, ax = plt.subplots(figsize=(14.0, 6.0), dpi=170)
    fig.patch.set_facecolor("white")

    eps = [r["epoch"] for r in telemetry]
    comp = [r["val_summary"]["composite_score"] for r in telemetry]
    real50 = [r["val_summary"]["val_real_mAP50"] for r in telemetry]
    uni50 = [r["val_summary"].get("val_real_person_unified_mAP50", 0.0) for r in telemetry]
    sim50 = [r["val_summary"]["val_sim_mAP50"] for r in telemetry]
    best_ep = run_summary.get("selected_epoch", eps[int(np.argmax(comp))])
    s1_end = _stage1_end_epoch(telemetry, run_summary)

    if s1_end > 0 and s1_end < eps[-1]:
        ax.axvspan(eps[0], s1_end, color="#DBEAFE", alpha=0.40, label=f"Giai đoạn 1 (Ep 1–{s1_end}): Khóa nền COCO, dạy 15 lớp mới")
        ax.axvline(s1_end, color="#2563EB", ls="--", lw=1.4)

    ax.plot(eps, real50, color="#2563EB", lw=2.2, label="Phân biệt Bác sĩ/Bệnh nhân thật (Val mAP@50 %)")
    ax.plot(eps, uni50, color="#D97706", lw=1.9, ls="-.", label="Giữ khả năng nhận người nói chung COCO (Val Person Unified %)")
    ax.plot(eps, sim50, color="#16A34A", lw=2.2, label="Học 17 lớp thiết bị mô phỏng (Val Sim mAP@50 %)")
    ax.plot(eps, comp, color="#7C3AED", lw=2.8, linestyle="--", label="Điểm tổng hợp chọn model (Composite Val Score)")

    best_val = comp[eps.index(best_ep)] if best_ep in eps else max(comp)
    ax.axvline(best_ep, color="#DC2626", linestyle=":", lw=2.0)
    ax.scatter([best_ep], [best_val], s=120, color="#DC2626", zorder=5)
    ax.annotate(
        f"Đỉnh phong độ (Epoch {best_ep})\nComposite = {best_val:.2f}\nLưu checkpoint tốt nhất ở đây!",
        xy=(best_ep, best_val),
        xytext=(max(eps[0], best_ep - 10), min(98, best_val + 14)),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.5},
        fontsize=9.0, fontweight="bold", color="#991B1B",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF2F2", "ec": "#DC2626"},
    )
    if run_summary.get("early_stop_triggered"):
        stop_ep = run_summary.get("early_stop_epoch", eps[-1])
        ax.axvspan(best_ep, stop_ep, color="#FEF3C7", alpha=0.45, label=f"Theo dõi {stop_ep - best_ep} epoch không tăng → Tự dừng chống học vẹt")

    ax.set_xlabel("Vòng học (Epoch)")
    ax.set_ylabel("Độ chính xác (%) / Điểm tổng hợp")
    ax.set_ylim(0, 110)
    ax.set_title("Hành Trình Học 2 Giai Đoạn Của AI: Bảo Vệ Nền COCO → Đạt Đỉnh → Tự Dừng Đúng Lúc (0% Chạm Test)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save_fig(fig, out_path)


def plot_05_real_vs_sim_tradeoff(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """05: Real vs Sim tradeoff frontier + TP/FN/FP volume comparison across milestones."""
    _configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=170)
    fig.patch.set_facecolor("white")

    # Left: Scatter trajectory (Real 2-Cls mAP50 vs Sim 17-Cls mAP50)
    ax = axes[0]
    ax.add_patch(plt.Rectangle((70, 85), 30, 15, fc="#DCFCE7", ec="#16A34A", ls="--", lw=1.2, alpha=0.55, label="Vùng lý tưởng (Real≥70% & Sim≥85%)"))
    xs = [m["slices"]["real_2class"]["mAP50"] for _, m in models]
    ys = [m["slices"]["sim_17class_custom"]["mAP50"] for _, m in models]
    palette = ["#64748B", "#94A3B8", "#F59E0B", "#2563EB", "#16A34A", "#7C3AED"]

    for i, ((lbl, _), xv, yv) in enumerate(zip(models, xs, ys)):
        col = palette[i % len(palette)]
        is_last = i == len(models) - 1
        ax.scatter([xv], [yv], s=260 if is_last else 150, color=col, edgecolor="#0F172A", linewidth=1.6 if is_last else 1.0, zorder=5)
        ax.annotate(
            f"{lbl.replace(chr(10), ' ')}\n({xv:.1f}%, {yv:.1f}%)",
            xy=(xv, yv),
            xytext=(xv + (2.0 if xv < 80 else -18.0), yv + (-10.0 if yv > 85 else 4.0)),
            fontsize=8.3,
            fontweight="bold" if is_last else "normal",
            color="#0F172A",
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.1},
        )
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Nhận diện Người Thật 2-Lớp — Real Test mAP@50 (%)")
    ax.set_ylabel("Nhận diện 17 Lớp Thiết Bị — Sim Test mAP@50 (%)")
    ax.set_title("1. Bản Đồ 'Không Đánh Đổi': Người Thật vs Thiết Bị Mô Phỏng", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Real Test (127 GT) TP / FN / FP stacked counts per model
    ax2 = axes[1]
    names = [lbl.replace("\n", " ") for lbl, _ in models]
    y = np.arange(len(names))
    tps = [m["slices"].get("real_all17_unfiltered", m["slices"]["real_2class"]).get("op_tp", 0) for _, m in models]
    fns = [m["slices"].get("real_all17_unfiltered", m["slices"]["real_2class"]).get("op_fn", 0) for _, m in models]
    fps = [m["slices"].get("real_all17_unfiltered", m["slices"]["real_2class"]).get("op_fp", 0) for _, m in models]
    h = 0.25
    ax2.barh(y + h, tps, height=h, color="#16A34A", label="Bắt đúng (TP)")
    ax2.barh(y, fns, height=h, color="#F59E0B", label="Bỏ sót (FN)")
    ax2.barh(y - h, fps, height=h, color="#EF4444", label="Báo nhầm (FP)")
    for yi, tp, fn, fp in zip(y, tps, fns, fps):
        ax2.text(tp + 1.5, yi + h, str(tp), va="center", fontsize=8.0, fontweight="bold", color="#166534")
        ax2.text(fn + 1.5, yi, str(fn), va="center", fontsize=8.0, color="#B45309")
        ax2.text(fp + 1.5, yi - h, str(fp), va="center", fontsize=8.0, color="#B91C1C")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=8.8, fontweight="bold")
    ax2.set_xlim(0, max(135, max(tps + fns + fps) + 18))
    ax2.set_xlabel("Số lượng hộp dự đoán trên Real Test (127 người thật)")
    ax2.set_title("2. Đếm Hộp Thực Tế Trên Real Test: Bắt Đúng vs Sót vs Nhầm", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Góc Nhìn Tổng Quan: Tiến Hóa Qua Các Thế Hệ Model Trên Test Đóng Băng", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def _draw_boxes(img_bgr: np.ndarray, boxes: np.ndarray, confs: np.ndarray, clss: np.ndarray, title: str, coco_mode: bool = False) -> np.ndarray:
    canvas = img_bgr.copy()
    colors = {0: (0, 179, 255), 1: (255, 121, 41)}
    for (x1, y1, x2, y2), cf, cid in zip(boxes, confs, clss):
        c = int(cid)
        if coco_mode:
            if c == 0:
                cname, col = "coco:person", (0, 220, 220)
            elif c in {56, 57, 59}:
                cname, col = f"coco:{c}", (180, 180, 180)
            else:
                continue
        else:
            col = colors.get(c, (0, 229, 255))
            cname = CLASS_NAMES_17[c] if c < len(CLASS_NAMES_17) else f"cls{c}"
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(canvas, p1, p2, col, 2)
        txt = f"{cname} {cf:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(canvas, (p1[0], max(0, p1[1] - th - 5)), (p1[0] + tw + 4, p1[1]), col, -1)
        cv2.putText(canvas, txt, (p1[0] + 2, max(th + 2, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(canvas, title[:42], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def build_multi_model_gallery(
    model_specs: list[tuple[str, Path, bool]],
    img_dir: Path,
    prefix: str,
    out_path: Path,
    imgsz: int = 640,
    device: str = "cpu",
    n_samples: int = 4,
    equip_conf: float | dict[int, float] = 0.25,
) -> None:
    """Build multi-column side-by-side comparison gallery across available checkpoints."""
    imgs = sorted(img_dir.glob(f"{prefix}*.jpg")) if prefix else sorted(img_dir.glob("*.jpg"))
    if not imgs or not model_specs:
        return
    step = max(1, len(imgs) // n_samples)
    picked = [imgs[i * step] for i in range(min(n_samples, len(imgs)))]
    loaded = [(lbl, YOLO(str(p)), is_coco) for lbl, p, is_coco in model_specs if p.is_file()]
    if not loaded:
        return

    rows = []
    tw, th = 420, 315
    for img_p in picked:
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        cols = []
        for lbl, mod, is_coco in loaded:
            res = mod.predict(str(img_p), imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                b = res.boxes.xyxy.cpu().numpy()
                cf = res.boxes.conf.cpu().numpy()
                cl = res.boxes.cls.cpu().numpy().astype(int)
                if not is_coco and lbl.startswith("V3"):
                    if isinstance(equip_conf, dict):
                        keep = np.asarray(
                            [i for i, k in enumerate(cl) if k < 2 or cf[i] >= float(equip_conf.get(int(k), 0.25))],
                            dtype=int,
                        )
                        b, cf, cl = b[keep], cf[keep], cl[keep]
                    elif float(equip_conf) > 0.25:
                        keep = np.asarray([i for i, k in enumerate(cl) if k < 2 or cf[i] >= float(equip_conf)], dtype=int)
                        b, cf, cl = b[keep], cf[keep], cl[keep]
            else:
                b, cf, cl = np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
            vis = _draw_boxes(bgr, b, cf, cl, f"{lbl} | {img_p.name[:20]}", coco_mode=is_coco)
            cols.append(cv2.resize(vis, (tw, th)))
        rows.append(np.hstack(cols))
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))


# ==============================================================================
# TIER B: EXHAUSTIVE ML/DL DIAGNOSTICS FROM ALL LOGS (09..20)
# ==============================================================================


def plot_09_train_loss_and_e2e_dynamics(telemetry: list[dict[str, Any]], run_summary: dict[str, Any] | None, out_path: Path) -> None:
    """09: 6-panel loss & domain dynamics (Box/Cls, Generalization Gap, E2E o2m/o2o, Domain BCE, L1, Throughput)."""
    _configure_fonts()
    if not telemetry:
        return
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.6), dpi=170)
    fig.patch.set_facecolor("white")

    eps = [r["epoch"] for r in telemetry]
    ul = [r.get("ultralytics", {}) for r in telemetry]
    e2e = [r.get("e2e_and_domain", {}) for r in telemetry]
    tim = [r.get("timing", {}) for r in telemetry]
    s1_end = _stage1_end_epoch(telemetry, run_summary or {})

    # 1. Train vs Val Box/Cls loss
    ax = axes[0, 0]
    for key, lbl, col, ls in [
        ("train/box_loss", "Train Box", "#2563EB", "-"),
        ("val/box_loss", "Val Box", "#2563EB", "--"),
        ("train/cls_loss", "Train Cls", "#DC2626", "-"),
        ("val/cls_loss", "Val Cls", "#DC2626", "--"),
    ]:
        ax.plot(eps, [u.get(key, np.nan) for u in ul], label=lbl, color=col, linestyle=ls, lw=1.8)
    ax.set_title("1. Train vs Val Box & Cls Losses", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 2. Generalization Gap (Val - Train)
    ax = axes[0, 1]
    cls_gap = [u.get("gap/cls_loss", u.get("val/cls_loss", np.nan) - u.get("train/cls_loss", np.nan)) for u in ul]
    box_gap = [u.get("gap/box_loss", u.get("val/box_loss", np.nan) - u.get("train/box_loss", np.nan)) for u in ul]
    ax.plot(eps, cls_gap, label="Cls Gap (Val − Train)", color="#DC2626", lw=2.0)
    ax.plot(eps, box_gap, label="Box Gap (Val − Train)", color="#2563EB", lw=2.0)
    ax.axhline(0.0, color="#64748B", ls=":", lw=1.2)
    ax.set_title("2. Overfitting Monitor: Val − Train Loss Gap", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss Gap (thấp/ổn định = ít overfit)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 3. E2E one2many vs one2one branch losses + weights
    ax = axes[0, 2]
    ax.plot(eps, [e.get("o2m_cls_loss", 0) for e in e2e], label="o2m Cls", color="#F59E0B", lw=1.8)
    ax.plot(eps, [e.get("o2o_cls_loss", 0) for e in e2e], label="o2o Cls", color="#7C3AED", lw=1.8)
    ax.plot(eps, [e.get("o2m_box_loss", 0) for e in e2e], label="o2m Box", color="#F59E0B", ls="--", lw=1.5)
    ax.plot(eps, [e.get("o2o_box_loss", 0) for e in e2e], label="o2o Box", color="#7C3AED", ls="--", lw=1.5)
    ax_w = ax.twinx()
    ax_w.plot(eps, [e.get("e2e_o2m_weight", 0) for e in e2e], color="#64748B", ls=":", label="w_o2m")
    ax_w.plot(eps, [e.get("e2e_o2o_weight", 0) for e in e2e], color="#0F172A", ls=":", label="w_o2o")
    ax_w.set_ylabel("Branch Weight", fontsize=8.5)
    ax.set_title("3. YOLO26 E2E Branches (one2many vs one2one)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 4. Per-domain BCE loss (Sim vs Pub Real) + ratio
    ax = axes[1, 0]
    ax.plot(eps, [e.get("domain_o2m_sim_bce", 0) for e in e2e], label="o2m Sim BCE/img", color="#2563EB", lw=1.8)
    ax.plot(eps, [e.get("domain_o2m_pub_bce", 0) for e in e2e], label="o2m Pub BCE/img", color="#16A34A", lw=1.8)
    ax.plot(eps, [e.get("domain_o2o_sim_bce", 0) for e in e2e], label="o2o Sim BCE/img", color="#2563EB", ls="--", lw=1.5)
    ax.plot(eps, [e.get("domain_o2o_pub_bce", 0) for e in e2e], label="o2o Pub BCE/img", color="#16A34A", ls="--", lw=1.5)
    ax.set_title("4. Per-Domain Masked BCE Loss / Image (Sim vs Real)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 5. L1 / DFL Regression Loss
    ax = axes[1, 1]
    t_l1 = [u.get("train/l1_loss", u.get("train/dfl_loss", np.nan)) for u in ul]
    v_l1 = [u.get("val/l1_loss", u.get("val/dfl_loss", np.nan)) for u in ul]
    ax.plot(eps, t_l1, label="Train L1/DFL", color="#EA580C", lw=1.9)
    ax.plot(eps, v_l1, label="Val L1/DFL", color="#EA580C", ls="--", lw=1.9)
    ax.set_title("5. Train vs Val L1/DFL Regression Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 6. Training Throughput & Pub/Sim BCE Balance
    ax = axes[1, 2]
    ratios = [e.get("pub_to_sim_bce_ratio", 0.0) for e in e2e]
    ips = [t.get("images_per_sec", 0.0) for t in tim]
    ax.plot(eps, ratios, color="#0D9488", lw=2.0, label="Pub/Sim o2m BCE Ratio")
    ax.axhline(1.0, color="#64748B", ls=":", lw=1.1)
    ax.set_ylabel("Pub / Sim BCE Ratio", color="#0D9488")
    ax_r = ax.twinx()
    ax_r.plot(eps, ips, color="#6366F1", ls="--", lw=1.6, label="Train Throughput (img/s)")
    ax_r.set_ylabel("Images / sec", color="#6366F1")
    ax.set_title("6. Domain Loss Balance & Training Speed", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.grid(True, linestyle="--", alpha=0.4)

    for ax_item in axes.flat:
        if s1_end > 0 and s1_end < eps[-1]:
            ax_item.axvline(s1_end, color="#2563EB", ls=":", lw=1.1, alpha=0.7)
        ax_item.spines["top"].set_visible(False)

    fig.suptitle("Training Loss Dynamics, Overfitting Gap, YOLO26 E2E Branches & Per-Domain BCE", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_08_train_loss_and_e2e_dynamics(telemetry: list[dict[str, Any]], out_path: Path) -> None:
    """Backward-compatible alias for plot_09_train_loss_and_e2e_dynamics."""
    plot_09_train_loss_and_e2e_dynamics(telemetry, None, out_path)


def plot_10_optimization_backbone_protection(telemetry: list[dict[str, Any]], run_summary: dict[str, Any], out_path: Path) -> None:
    """10: 4-panel audit of COCO backbone protection (Diff LR, BB vs Head grads, ΔW, COCO Drift vs Person Unified)."""
    _configure_fonts()
    if not telemetry:
        return
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 9.2), dpi=170)
    fig.patch.set_facecolor("white")

    eps = [r["epoch"] for r in telemetry]
    opt = [r.get("optimization", {}) for r in telemetry]
    ul = [r.get("ultralytics", {}) for r in telemetry]
    vs = [r.get("val_summary", {}) for r in telemetry]
    s1_end = _stage1_end_epoch(telemetry, run_summary)

    # 1. Differential LR Schedule (Head vs Backbone)
    ax = axes[0, 0]
    lr_head = [o.get("lr_head", u.get("lr/pg0", 0.0)) for o, u in zip(opt, ul)]
    lr_bb = [o.get("lr_backbone", u.get("lr/pg3", u.get("lr/pg0", 0.0))) for o, u in zip(opt, ul)]
    ax.plot(eps, lr_head, label="Head & Neck LR", color="#2563EB", lw=2.2)
    ax.plot(eps, lr_bb, label="COCO Backbone LR (Stage1=0, Stage2=Diff)", color="#16A34A", lw=2.2, ls="--")
    ax.set_title("1. Differential Learning Rate (Backbone vs Head)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.legend(fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 2. Pre-Clip Gradient L2 Norms (Backbone vs Head vs Total + Clip Rate)
    ax = axes[0, 1]
    ax.plot(eps, [o.get("grad_norm_mean", 0.0) for o in opt], label="Total Grad L2 (Mean)", color="#0F172A", lw=2.0)
    ax.plot(eps, [o.get("head_grad_norm_mean", 0.0) for o in opt], label="Head Grad L2 (Mean)", color="#F59E0B", lw=1.8)
    ax.plot(eps, [o.get("backbone_grad_norm_mean", 0.0) for o in opt], label="Backbone Grad L2 (Mean)", color="#16A34A", lw=1.8)
    ax.axhline(10.0, color="#DC2626", ls=":", lw=1.3, label="Clip Norm (10.0)")
    ax_c = ax.twinx()
    ax_c.plot(eps, [o.get("grad_clip_rate", 0.0) * 100.0 for o in opt], color="#EF4444", ls="--", alpha=0.65, lw=1.4, label="Clip Rate (%)")
    ax_c.set_ylabel("Clip Rate (%)", color="#EF4444")
    ax_c.set_ylim(0, 108)
    ax.set_title("2. Pre-Clip Gradient Norms (Backbone vs Head) & Clip Rate", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 3. Step Weight Update Delta ΔW (Backbone vs Head)
    ax = axes[1, 0]
    ax.plot(eps, [o.get("weight_delta_l2_norm", 0.0) for o in opt], label="Total ΔW L2 / epoch", color="#7C3AED", lw=2.0)
    ax.plot(eps, [o.get("head_weight_delta_l2_norm", 0.0) for o in opt], label="Head ΔW L2 / epoch", color="#F59E0B", lw=1.8, ls="--")
    ax.plot(eps, [o.get("backbone_weight_delta_l2_norm", 0.0) for o in opt], label="Backbone ΔW L2 / epoch", color="#16A34A", lw=1.8)
    ax.set_title("3. Parameter Update Magnitude ΔWeight L2 per Epoch", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ΔWeight L2")
    ax.legend(fontsize=8.3)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 4. Backbone Drift from COCO vs Val Real Person Unified Retention
    ax = axes[1, 1]
    drift = [o.get("backbone_drift_from_coco_l2", 0.0) for o in opt]
    uni = [v.get("val_real_person_unified_mAP50", 0.0) for v in vs]
    ax.plot(eps, drift, color="#DC2626", lw=2.2, label="Backbone Drift L2 from COCO Init")
    ax.set_ylabel("Backbone L2 Drift from COCO", color="#DC2626")
    ax_u = ax.twinx()
    ax_u.plot(eps, uni, color="#2563EB", lw=2.2, ls="--", label="Val Real Person Unified mAP@50 (%)")
    ax_u.set_ylabel("Val Real Person Unified mAP@50 (%)", color="#2563EB")
    ax_u.set_ylim(0, 105)
    ax.set_title("4. Catastrophic Forgetting Audit: COCO Drift vs Person Retention", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.grid(True, linestyle="--", alpha=0.4)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_u.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8.0)

    for a in axes.flat:
        if s1_end > 0 and s1_end < eps[-1]:
            a.axvline(s1_end, color="#2563EB", ls=":", lw=1.3, alpha=0.8)
        a.spines["top"].set_visible(False)

    fig.suptitle("Optimization & COCO Backbone Protection Audit (Zero Warmup Bias Shock · 2-Stage Unfreeze)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_11_val_trajectory_and_early_stop(telemetry: list[dict[str, Any]], run_summary: dict[str, Any], out_path: Path) -> None:
    """11: 4-panel validation trajectory across all slices, swaps, equip FPs, and early stop patience."""
    _configure_fonts()
    if not telemetry:
        return
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 9.2), dpi=170)
    fig.patch.set_facecolor("white")

    eps = [r["epoch"] for r in telemetry]
    vs = [r["val_summary"] for r in telemetry]
    best_ep = run_summary.get("selected_epoch", -1)
    s1_end = _stage1_end_epoch(telemetry, run_summary)

    # 1. Validation Real Slices
    ax = axes[0, 0]
    ax.plot(eps, [v["val_real_mAP50"] for v in vs], label="Real 2-Cls mAP50", color="#2563EB", lw=2.1)
    ax.plot(eps, [v["val_real_patient_mAP50"] for v in vs], label="Real Patient mAP50", color="#F59E0B", lw=1.8)
    ax.plot(eps, [v["val_real_doctor_mAP50"] for v in vs], label="Real Doctor mAP50", color="#0EA5E9", ls="--", lw=1.8)
    ax.plot(eps, [v.get("val_real_person_unified_mAP50", 0) for v in vs], label="Real Person Unified mAP50", color="#7C3AED", ls="-.", lw=1.8)
    ax.plot(eps, [v["val_real_all17_op_f1"] for v in vs], label="Real All-17 F1@0.25", color="#16A34A", lw=2.0)
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.6)
    ax.set_title("1. Validation Real Slices (%)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7.8, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 2. Sim 17-Cls & Composite Score Breakdown
    ax = axes[0, 1]
    ax.plot(eps, [v["val_sim_mAP50"] for v in vs], label="Sim 17-Cls mAP50", color="#16A34A", lw=2.1)
    ax.plot(eps, [v["val_sim_mAP50_95"] for v in vs], label="Sim 17-Cls mAP50-95", color="#0D9488", ls="--", lw=1.8)
    ax.plot(eps, [v["composite_score"] for v in vs], label="Composite Val Score", color="#7C3AED", lw=2.5)
    if any(v.get("real_score", 0) > 0 for v in vs):
        ax.plot(eps, [v.get("real_score", 0) for v in vs], label="Real Sub-Score", color="#2563EB", ls=":", lw=1.6)
        ax.plot(eps, [v.get("sim_score", 0) for v in vs], label="Sim Sub-Score", color="#F59E0B", ls=":", lw=1.6)
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.6, label=f"Best Ep {best_ep}")
    ax.set_title("2. Sim 17-Cls & Composite Selection Score", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7.8, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 3. Equipment FPs & Person Role Swaps on Val Real
    ax = axes[1, 0]
    eq_fps = [v["val_real_equip_fp"] for v in vs]
    swaps_p2d = [r.get("val_real_swaps", {}).get("patient_as_doctor", 0) for r in telemetry]
    swaps_d2p = [r.get("val_real_swaps", {}).get("doctor_as_patient", 0) for r in telemetry]
    ax.bar(eps, eq_fps, color="#FCA5A5", alpha=0.85, label="Equipment Hallucination FPs")
    ax.plot(eps, swaps_p2d, color="#D97706", lw=1.9, marker=".", label="Swap: Patient → Doctor")
    ax.plot(eps, swaps_d2p, color="#2563EB", lw=1.9, ls="--", marker=".", label="Swap: Doctor → Patient")
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.5)
    ax.set_title("3. Val Real Hallucinations (Equip FP) & Role Swaps", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Error Count on Val Real")
    ax.legend(fontsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 4. Early-Stop Patience & Best Score Monotonic Curve
    ax = axes[1, 1]
    ax.plot(eps, [v["epochs_since_best"] for v in vs], color="#0F172A", marker=".", lw=1.9, label="Epochs Since Best")
    ax.axhline(run_summary.get("hyperparams", {}).get("patience", 15), color="#DC2626", ls="--", lw=1.5, label="Patience Limit")
    w_ep = run_summary.get("hyperparams", {}).get("warmup_min_epoch", 20)
    if w_ep < eps[-1]:
        ax.axvline(w_ep, color="#F59E0B", ls="-.", lw=1.3, label=f"Early-Stop Armed (Ep {w_ep})")
    ax_b = ax.twinx()
    ax_b.plot(eps, [v.get("best_composite_so_far", v["composite_score"]) for v in vs], color="#7C3AED", ls="--", lw=1.8, label="Best Composite So Far")
    ax_b.set_ylabel("Best Composite Score", color="#7C3AED")
    ax.set_title("4. Early-Stop Patience Audit (0% Test Leakage)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Epochs Since Best")
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.4)

    for a in axes.flat:
        if s1_end > 0 and s1_end < eps[-1]:
            a.axvline(s1_end, color="#2563EB", ls=":", lw=1.1, alpha=0.6)
        a.spines["top"].set_visible(False)

    fig.suptitle("Validation Trajectory, Hallucination & Early-Stopping Audit (Strictly Val-Only)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_09_val_trajectory_and_early_stop(telemetry: list[dict[str, Any]], run_summary: dict[str, Any], out_path: Path) -> None:
    """Backward-compatible alias for plot_11_val_trajectory_and_early_stop."""
    plot_11_val_trajectory_and_early_stop(telemetry, run_summary, out_path)


def plot_12_val_diagnostics_over_epochs(telemetry: list[dict[str, Any]], run_summary: dict[str, Any], out_path: Path) -> None:
    """12: 4-panel deep Val diagnostics over epochs (Error Taxonomy, S/M/L Recall, ECE, TP/FP Conf & IoU)."""
    _configure_fonts()
    if not telemetry:
        return
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 9.2), dpi=170)
    fig.patch.set_facecolor("white")

    eps = [r["epoch"] for r in telemetry]
    dr_list = [r.get("val_real_diag", {}) for r in telemetry]
    ds_list = [r.get("val_sim_diag", {}) for r in telemetry]
    best_ep = run_summary.get("selected_epoch", -1)

    # 1. Val Real Error Taxonomy over epochs
    ax = axes[0, 0]
    for k, lbl, col in [
        ("tp", "True Positives (TP)", "#16A34A"),
        ("missed_fn", "Missed GT (FN)", "#EF4444"),
        ("class_confusion", "Class Swap", "#F59E0B"),
        ("equipment_hallucination_fp", "Equip Halluc FP", "#8B5CF6"),
        ("background_fp", "Background FP", "#64748B"),
    ]:
        ax.plot(eps, [d.get("error_taxonomy", {}).get(k, 0) for d in dr_list], label=lbl, color=col, lw=1.9)
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.4)
    ax.set_title("1. Val Real Error Taxonomy Across Epochs", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8.0, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 2. Val Scale Recall (Small / Medium / Large) over epochs
    ax = axes[0, 1]
    for bk, col in [("small", "#EF4444"), ("medium", "#F59E0B"), ("large", "#16A34A")]:
        ax.plot(eps, [d.get("size_buckets", {}).get(bk, {}).get("recall", 0.0) for d in ds_list], label=f"Sim {bk.title()}", color=col, lw=2.0)
        ax.plot(eps, [d.get("size_buckets", {}).get(bk, {}).get("recall", 0.0) for d in dr_list], label=f"Real {bk.title()}", color=col, lw=1.5, ls="--", alpha=0.8)
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.4)
    ax.set_title("2. Val Recall by Object Size (Small / Medium / Large)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=7.8, ncol=3)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 3. Calibration Error (ECE) over epochs
    ax = axes[1, 0]
    ax.plot(eps, [d.get("ece", 0.0) for d in dr_list], label="Val Real ECE", color="#F59E0B", lw=2.0)
    ax.plot(eps, [d.get("ece", 0.0) for d in ds_list], label="Val Sim ECE", color="#2563EB", lw=2.0)
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.4)
    ax.set_title("3. Expected Calibration Error (ECE — Lower Is Better)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ECE")
    ax.legend(fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 4. Mean TP Conf vs Mean FP Conf & Mean TP IoU
    ax = axes[1, 1]
    ax.plot(eps, [d.get("mean_tp_conf", 0.0) for d in dr_list], label="Real TP Conf", color="#16A34A", lw=2.0)
    ax.plot(eps, [d.get("mean_fp_conf", 0.0) for d in dr_list], label="Real FP Conf", color="#EF4444", lw=1.8, ls="--")
    ax.plot(eps, [d.get("mean_tp_conf", 0.0) for d in ds_list], label="Sim TP Conf", color="#2563EB", lw=1.9)
    ax.plot(eps, [d.get("mean_fp_conf", 0.0) for d in ds_list], label="Sim FP Conf", color="#9333EA", lw=1.7, ls="--")
    ax.plot(eps, [d.get("mean_tp_iou", 0.0) for d in ds_list], label="Sim Mean TP IoU", color="#0D9488", lw=1.7, ls=":")
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.4)
    ax.set_title("4. Confidence Separation (TP vs FP) & Mean TP IoU", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7.8, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)

    for a in axes.flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle("Epoch-by-Epoch Validation Error Taxonomy, Scale Sensitivity & Calibration Diagnostics", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_13_sim_17cls_epoch_heatmap(telemetry: list[dict[str, Any]], run_summary: dict[str, Any] | None, out_path: Path) -> None:
    """13: Heatmap of all 17 classes mAP50 across epochs on Sim Val with stage & best-epoch markers."""
    _configure_fonts()
    if not telemetry:
        return
    eps = [r["epoch"] for r in telemetry]
    mat = np.zeros((17, len(eps)), dtype=float)
    for j, r in enumerate(telemetry):
        pc = r.get("val_sim_per_class_mAP50", {})
        for i, cname in enumerate(CLASS_NAMES_17):
            mat[i, j] = pc.get(cname, 0.0)

    fig, ax = plt.subplots(figsize=(max(11, min(20, len(eps) * 0.25 + 4)), 7.0), dpi=170)
    fig.patch.set_facecolor("white")
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_yticks(np.arange(17))
    ax.set_yticklabels(CLASS_NAMES_17, fontsize=9.2, fontweight="bold")
    step = max(1, len(eps) // 20)
    ax.set_xticks(np.arange(0, len(eps), step))
    ax.set_xticklabels([str(eps[k]) for k in range(0, len(eps), step)], fontsize=8.5)
    ax.set_xlabel("Epoch")

    rs = run_summary or {}
    s1_end = _stage1_end_epoch(telemetry, rs)
    if s1_end in eps:
        ax.axvline(eps.index(s1_end), color="#2563EB", ls="--", lw=1.8, label=f"Unfreeze Ep {s1_end}")
    best_ep = rs.get("selected_epoch", -1)
    if best_ep in eps:
        ax.axvline(eps.index(best_ep), color="#DC2626", ls=":", lw=2.2, label=f"Best Ep {best_ep}")
    if (s1_end in eps) or (best_ep in eps):
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    ax.set_title("Val Sim 17-Class Learning Heatmap (mAP@50 % Across All Epochs)", fontsize=12.5, fontweight="bold", pad=10)
    plt.colorbar(im, ax=ax, label="mAP@50 (%)")
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_10_sim_17cls_epoch_heatmap(telemetry: list[dict[str, Any]], out_path: Path) -> None:
    """Backward-compatible alias for plot_13_sim_17cls_epoch_heatmap."""
    plot_13_sim_17cls_epoch_heatmap(telemetry, None, out_path)


def plot_14_test_milestone_comparison(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """14: Fair apples-to-apples multi-panel benchmark with transparent slice scope annotations."""
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), dpi=170)
    fig.patch.set_facecolor("white")
    names = [lbl for lbl, _ in models]
    x = np.arange(len(names))
    w = 0.25

    panels = [
        ("1. Real Public Test 2-Cls (Test_V1_Frozen · 42 imgs — Cùng Tập 100%)", "real_2class"),
        ("2. Real Person Unified (Test_V1_Frozen · 42 imgs — Đo Nền COCO)", "real_person_unified"),
        ("3. External CCTV Person (*E4=27 imgs in-domain | v3=226 imgs zero-shot)", "ext_hospital_person_person_unified"),
        ("4. Sim Godot Test 17-Cls (884 imgs — Full Untruncated PR-Curve)", "sim_17class_custom"),
    ]
    cols = ["#2563EB", "#F59E0B", "#16A34A"]
    for ax, (title, key) in zip(axes.flat, panels):
        m50, m95, f1 = [], [], []
        for _, m in models:
            sl = m["slices"].get(key)
            if sl is None and key == "ext_hospital_person_person_unified":
                sl = m["slices"].get("test_patient_cctv_person_unified") or m["slices"].get("test_cctv_person_external_1class", {})
            sl = sl or {}
            m50.append(sl.get("mAP50", 0.0))
            m95.append(sl.get("mAP50_95", 0.0))
            f1.append(sl.get("op_f1", 0.0))
        b1 = ax.bar(x - w, m50, width=w, label="mAP@50 (%)", color=cols[0])
        b2 = ax.bar(x, m95, width=w, label="mAP@50-95 (%)", color=cols[1])
        b3 = ax.bar(x + w, f1, width=w, label="F1 @ op_conf (%)", color=cols[2])
        for bars in (b1, b2, b3):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=10, ha="right", fontsize=8.8)
        ax.set_ylim(0, 116)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Single-Shot Frozen Test Benchmark Across All Milestones (Fair Untruncated PR-Curves)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_11_test_milestone_comparison(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """Backward-compatible alias for plot_14_test_milestone_comparison."""
    plot_14_test_milestone_comparison(models, out_path)


def plot_15_test_sim_17cls_per_class_delta(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """15: Ranked per-class breakdown of all 17 Sim classes + green/red Delta vs E4."""
    _configure_fonts()
    new_m = models[-1][1]
    e4_m = next((m for lbl, m in models if "E4" in lbl), None)
    pc_new = new_m["slices"]["sim_17class_custom"].get("per_class", {})
    pc_e4 = e4_m["slices"]["sim_17class_custom"].get("per_class", {}) if e4_m else {}

    ranked = sorted(CLASS_NAMES_17, key=lambda c: pc_new.get(c, {}).get("mAP50", 0.0))
    y = np.arange(len(ranked))

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 7.6), dpi=170, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: Ranked mAP50 & mAP50-95 per class
    ax = axes[0]
    v50 = [pc_new.get(c, {}).get("mAP50", 0.0) for c in ranked]
    v95 = [pc_new.get(c, {}).get("mAP50_95", 0.0) for c in ranked]
    h = 0.38
    ax.barh(y + h / 2, v50, height=h, color="#2563EB", label="mAP@50 (%)")
    ax.barh(y - h / 2, v95, height=h, color="#F59E0B", label="mAP@50-95 (%)")
    for yi, a50, a95 in zip(y, v50, v95):
        ax.text(a50 + 0.8, yi + h / 2, f"{a50:.1f}%", va="center", fontsize=8.0, fontweight="bold", color="#1E3A8A")
        ax.text(a95 + 0.8, yi - h / 2, f"{a95:.1f}%", va="center", fontsize=7.6, color="#92400E")
    ax.set_yticks(y)
    ax.set_yticklabels(ranked, fontsize=9.2, fontweight="bold")
    ax.set_xlim(0, 114)
    ax.set_xlabel("Độ chính xác (%)")
    ax.set_title("1. Chi Tiết Đủ 17 Lớp Trên Sim Test (Xếp Từ Thấp → Cao)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Delta vs E4 (mAP50)
    ax2 = axes[1]
    if pc_e4:
        deltas = [pc_new.get(c, {}).get("mAP50", 0.0) - pc_e4.get(c, {}).get("mAP50", 0.0) for c in ranked]
        bar_cols = ["#16A34A" if d >= 0 else "#EF4444" for d in deltas]
        ax2.barh(y, deltas, height=0.58, color=bar_cols)
        ax2.axvline(0.0, color="#0F172A", lw=1.2)
        lim = max(12.0, max(abs(d) for d in deltas) + 4.5)
        ax2.set_xlim(-lim, lim)
        for yi, d in zip(y, deltas):
            ax2.text(d + (0.5 if d >= 0 else -0.5), yi, f"{d:+.1f}%", va="center", ha="left" if d >= 0 else "right", fontsize=8.2, fontweight="bold")
        ax2.set_title("2. Chênh Lệch mAP@50: YOLO26n v3 Mới − Phase 2 E4 Cũ", fontsize=11.5, fontweight="bold")
        ax2.set_xlabel("Delta mAP@50 (%) — Xanh = v3 thắng | Đỏ = E4 cao hơn")
    else:
        precs = [pc_new.get(c, {}).get("precision", 0.0) for c in ranked]
        recs = [pc_new.get(c, {}).get("recall", 0.0) for c in ranked]
        ax2.barh(y + h / 2, precs, height=h, color="#16A34A", label="Precision (%)")
        ax2.barh(y - h / 2, recs, height=h, color="#7C3AED", label="Recall (%)")
        ax2.set_xlim(0, 114)
        ax2.set_title("2. Precision vs Recall Từng Lớp (Sim Test)", fontsize=11.5, fontweight="bold")
        ax2.legend(loc="lower right")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(ranked))
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Phân Tích Sâu 17 Lớp Thiết Bị & Nhân Vật Trên Tập Sim Test (884 Ảnh)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_16_test_real_patient_doctor_deepdive(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """16: Real Patient vs Doctor vs Unified progression + Raw vs Calibrated equip_conf + External Zero-Shot CCTV."""
    _configure_fonts()
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), dpi=170)
    fig.patch.set_facecolor("white")

    # Panel 1: Patient vs Doctor vs Person Unified mAP50 across models
    ax = axes[0]
    names = [lbl.replace("\n", " ") for lbl, _ in models]
    x = np.arange(len(names))
    w = 0.25
    pat = [m["slices"]["real_2class"].get("per_class", {}).get("patient", {}).get("mAP50", 0.0) for _, m in models]
    doc = [m["slices"]["real_2class"].get("per_class", {}).get("doctor", {}).get("mAP50", 0.0) for _, m in models]
    uni = [m["slices"]["real_person_unified"]["mAP50"] for _, m in models]
    for dx, vals, lbl, col in [(-w, pat, "Patient mAP@50", "#F59E0B"), (0, doc, "Doctor mAP@50", "#2563EB"), (w, uni, "Person Unified", "#16A34A")]:
        bs = ax.bar(x + dx, vals, width=w, label=lbl, color=col)
        for b in bs:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8.0)
    ax.set_ylim(0, 114)
    ax.set_title("1. Người Thật: Patient vs Doctor vs Unified", fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 2: Impact of Val-calibrated equip_conf (Raw 0.25 vs Calibrated) on v3
    ax2 = axes[1]
    new_m = models[-1][1]
    sl = new_m["slices"]
    r_raw = sl.get("real_all17_raw_025", sl.get("real_all17_unfiltered", sl["real_2class"]))
    r_cal = sl.get("real_all17_unfiltered", sl["real_2class"])
    s_raw = sl.get("sim_17class_raw_025", sl["sim_17class_custom"])
    s_cal = sl["sim_17class_custom"]
    cats2 = ["Real All-17\nOp Precision", "Real All-17\nOp F1", "Sim 17-Cls\nOp Recall", "Sim 17-Cls\nOp F1"]
    v_raw = [r_raw.get("op_precision", 0), r_raw.get("op_f1", 0), s_raw.get("op_recall", 0), s_raw.get("op_f1", 0)]
    v_cal = [r_cal.get("op_precision", 0), r_cal.get("op_f1", 0), s_cal.get("op_recall", 0), s_cal.get("op_f1", 0)]
    x2 = np.arange(len(cats2))
    eq_lbl = new_m.get("equip_conf_override") or 0.25
    b_r = ax2.bar(x2 - 0.18, v_raw, width=0.36, color="#94A3B8", label="Raw equip_conf=0.25")
    b_c = ax2.bar(x2 + 0.18, v_cal, width=0.36, color="#2563EB", label=f"Calibrated equip_conf={eq_lbl}")
    for bars in (b_r, b_c):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats2, fontsize=8.5)
    ax2.set_ylim(0, 115)
    ax2.set_title(f"2. Tác Động Calibration (Real EqFP: {r_raw.get('equipment_fp_count', 0)}→{r_cal.get('equipment_fp_count', 0)})", fontweight="bold")
    ax2.legend(fontsize=8.0, loc="lower right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 3: Zero-Shot External CCTV Benchmarks (hospital_person & giam_sat)
    ax3 = axes[2]
    hp_u = sl.get("ext_hospital_person_person_unified", {})
    gs_u = sl.get("ext_giam_sat_person_unified", {})
    hp_eq = sl.get("ext_hospital_person_all17_unfiltered", {}).get("equipment_fp_count", 0)
    gs_eq = sl.get("ext_giam_sat_all17_unfiltered", {}).get("equipment_fp_count", 0)
    ext_labels = [
        f"hospital_person\n(226 imgs, eqFP={hp_eq})",
        f"giam_sat (fixed poly)\n(119 imgs, eqFP={gs_eq})",
    ]
    x3 = np.arange(2)
    for dx, key, lbl, col in [(-0.25, "mAP50", "mAP@50", "#2563EB"), (0.0, "mAP50_95", "mAP@50-95", "#F59E0B"), (0.25, "op_f1", "F1@0.25", "#16A34A")]:
        vals = [hp_u.get(key, 0.0), gs_u.get(key, 0.0)]
        bs = ax3.bar(x3 + dx, vals, width=0.24, label=lbl, color=col)
        for b in bs:
            h = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(ext_labels, fontsize=8.5, fontweight="bold")
    ax3.set_ylim(0, 114)
    ax3.set_title("3. Kiểm Thử Zero-Shot CCTV Ngoại Vi (v3 Mới)", fontweight="bold")
    ax3.legend(fontsize=8.0, loc="upper right")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle("Chẩn Đoán Chuyên Sâu Người Thật, Hiệu Chỉnh Ngưỡng Thiết Bị & Camera CCTV Ngoại Vi", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_17_confusion_and_error_taxonomy(new_m: dict[str, Any], out_path: Path) -> None:
    """17: Sim 18x18 normalized confusion matrix (annotated) + Real vs Sim error taxonomy."""
    _configure_fonts()
    diag = new_m.get("diagnostics", {})
    sim_d = diag.get("sim_17class", {})
    real_d = diag.get("real_all17", {})

    fig, axes = plt.subplots(1, 2, figsize=(18.0, 7.6), dpi=170, gridspec_kw={"width_ratios": [1.35, 0.9]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    cm = np.asarray(sim_d.get("confusion_matrix", np.zeros((18, 18))), dtype=float)
    cm_labels = sim_d.get("confusion_matrix_labels", CLASS_NAMES_17 + ["background"])
    row_sums = np.maximum(1.0, cm.sum(axis=1, keepdims=True))
    cm_norm = cm / row_sums
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for r_i in range(cm_norm.shape[0]):
        for c_i in range(cm_norm.shape[1]):
            v = cm_norm[r_i, c_i]
            if v >= 0.05:
                ax.text(c_i, r_i, f"{v*100:.0f}", ha="center", va="center", fontsize=6.2, color="white" if v > 0.55 else "#0F172A")
    ax.set_xticks(np.arange(len(cm_labels)))
    ax.set_yticks(np.arange(len(cm_labels)))
    ax.set_xticklabels(cm_labels, rotation=45, ha="right", fontsize=7.6)
    ax.set_yticklabels(cm_labels, fontsize=7.6)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title("1. Sim 17-Class + Background Normalized Confusion Matrix (%)", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax2 = axes[1]
    tax_keys = ["tp", "localization_error", "class_confusion", "equipment_hallucination_fp", "background_fp", "missed_fn"]
    tax_names = ["True Positive\n(Exact)", "Loc Error\n(0.1≤IoU<0.5)", "Class Swap\n(Wrong Cls)", "Equip Halluc.\n(2..16 on Real)", "Background\nFP", "Missed\nGT (FN)"]
    rt = real_d.get("error_taxonomy", {})
    st = sim_d.get("error_taxonomy", {})
    r_vals = [rt.get(k, 0) for k in tax_keys]
    s_vals = [st.get(k, 0) for k in tax_keys]
    r_tot = max(1, sum(r_vals))
    s_tot = max(1, sum(s_vals))
    y = np.arange(len(tax_keys))[::-1]
    h = 0.35
    ax2.barh(y + h / 2, [v / r_tot * 100 for v in r_vals], height=h, color="#F59E0B", label=f"Real Test (n={sum(r_vals)})")
    ax2.barh(y - h / 2, [v / s_tot * 100 for v in s_vals], height=h, color="#2563EB", label=f"Sim Test (n={sum(s_vals)})")
    for yp, rv, sv in zip(y, r_vals, s_vals):
        ax2.text(max(rv / r_tot, sv / s_tot) * 100 + 1.5, yp, f"Real:{rv} | Sim:{sv}", va="center", fontsize=8.2, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(tax_names, fontsize=8.8)
    ax2.set_xlim(0, 122)
    ax2.set_xlabel("Share of All Detections + Missed GT (%)")
    ax2.set_title("2. Error Taxonomy Breakdown (Real vs Sim)", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Confusion Matrix & Prediction Error Taxonomy on Frozen Test", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_12_confusion_and_error_taxonomy(new_m: dict[str, Any], out_path: Path) -> None:
    """Backward-compatible alias for plot_17_confusion_and_error_taxonomy."""
    plot_17_confusion_and_error_taxonomy(new_m, out_path)


def plot_18_pr_f1_iou_size_calibration(new_m: dict[str, Any], val_cal: dict[str, Any] | None, out_path: Path) -> None:
    """18: 6-panel diagnostics: PR curves, Conf & Val-Calibration sweep, IoU sweep, Scale S/M/L, ECE, TP/FP hist."""
    _configure_fonts()
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.8), dpi=170)
    fig.patch.set_facecolor("white")

    sl = new_m["slices"]
    diag = new_m.get("diagnostics", {})
    real_d = diag.get("real_all17", {})
    sim_d = diag.get("sim_17class", {})

    # 1. PR Curves
    ax = axes[0, 0]
    r_pr = sl.get("real_2class", {}).get("pr_curves", {})
    for cname, col in [("patient", "#F59E0B"), ("doctor", "#2563EB")]:
        if cname in r_pr:
            ax.plot(r_pr[cname]["recall"], r_pr[cname]["precision"], label=f"Real {cname}", color=col, lw=2.2)
    s_pr = sl.get("sim_17class_custom", {}).get("pr_curves", {})
    for cname, col in [("water_dispenser", "#EF4444"), ("stretcher_cart", "#8B5CF6"), ("hospital_bed", "#16A34A")]:
        if cname in s_pr:
            ax.plot(s_pr[cname]["recall"], s_pr[cname]["precision"], label=f"Sim {cname}", color=col, ls="--", lw=1.7)
    ax.set_title("1. Precision-Recall Curves", fontweight="bold")
    ax.set_xlabel("Recall (%)")
    ax.set_ylabel("Precision (%)")
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 2. Confidence Threshold Sweep + Val Calibration Curve
    ax = axes[0, 1]
    cs_r = real_d.get("conf_sweep", [])
    cs_s = sim_d.get("conf_sweep", [])
    if cs_r:
        ax.plot([x["conf"] for x in cs_r], [x["f1"] for x in cs_r], marker="o", label="Test Real All-17 F1 (%)", color="#F59E0B", lw=2.0)
        ax.plot([x["conf"] for x in cs_r], [x["equip_fp"] for x in cs_r], marker="x", label="Test Real Equip FPs", color="#DC2626", ls=":", lw=1.8)
    if cs_s:
        ax.plot([x["conf"] for x in cs_s], [x["f1"] for x in cs_s], marker="s", label="Test Sim 17-Cls F1 (%)", color="#2563EB", lw=2.0)
    if val_cal:
        cal_sw = val_cal.get("sweep", [])
        if cal_sw:
            ax.plot([x["equip_conf"] for x in cal_sw], [x["calibration_score"] for x in cal_sw], color="#16A34A", ls="-.", lw=1.7, label="Val Calib Score")
        ax.axvline(val_cal.get("recommended_equip_conf", 0.25), color="#16A34A", ls="--", label=f"Val Equip Conf={val_cal.get('recommended_equip_conf')}")
    ax.set_title("2. Confidence Sweep & Val Equip Calibration", fontweight="bold")
    ax.set_xlabel("Confidence Threshold")
    ax.legend(fontsize=7.5)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 3. IoU Threshold Sweep
    ax = axes[0, 2]
    r_iou = sl.get("real_2class", {}).get("iou_sweep_mAP", {})
    s_iou = sl.get("sim_17class_custom", {}).get("iou_sweep_mAP", {})
    if r_iou:
        ax.plot([float(k) for k in r_iou], list(r_iou.values()), marker="o", label="Real 2-Cls mAP@IoU", color="#F59E0B", lw=2.0)
    if s_iou:
        ax.plot([float(k) for k in s_iou], list(s_iou.values()), marker="s", label="Sim 17-Cls mAP@IoU", color="#2563EB", lw=2.0)
    ax.set_title("3. Localization Precision Across IoU 0.50→0.95", fontweight="bold")
    ax.set_xlabel("IoU Threshold")
    ax.set_ylabel("mAP (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 4. Object Scale Recall
    ax = axes[1, 0]
    sb_r = real_d.get("size_buckets", {})
    sb_s = sim_d.get("size_buckets", {})
    bk_names = ["small", "medium", "large"]
    xb = np.arange(3)
    w = 0.35
    ax.bar(xb - w / 2, [sb_r.get(k, {}).get("recall", 0) for k in bk_names], width=w, color="#F59E0B", label="Real Test Recall@0.5")
    ax.bar(xb + w / 2, [sb_s.get(k, {}).get("recall", 0) for k in bk_names], width=w, color="#2563EB", label="Sim Test Recall@0.5")
    for i, k in enumerate(bk_names):
        ax.text(i - w / 2, sb_r.get(k, {}).get("recall", 0) + 1.5, f"{sb_r.get(k, {}).get('recall', 0):.1f}%\n(n={sb_r.get(k, {}).get('gt_boxes', 0)})", ha="center", fontsize=7.5)
        ax.text(i + w / 2, sb_s.get(k, {}).get("recall", 0) + 1.5, f"{sb_s.get(k, {}).get('recall', 0):.1f}%\n(n={sb_s.get(k, {}).get('gt_boxes', 0)})", ha="center", fontsize=7.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(["Small (<32²)", "Medium (32²..96²)", "Large (>96²)"])
    ax.set_ylim(0, 118)
    ax.set_title("4. Recall by Object Scale (@640px)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # 5. Reliability Diagram (ECE)
    ax = axes[1, 1]
    ax.plot([0, 1], [0, 1], ls="--", color="#64748B", label="Perfect Calibration")
    for lbl, d, col in [("Real", real_d, "#F59E0B"), ("Sim", sim_d, "#2563EB")]:
        cal = d.get("calibration", {})
        bins = [b for b in cal.get("bins", []) if b["count"] > 0]
        if bins:
            ax.plot([b["avg_conf"] for b in bins], [b["accuracy"] for b in bins], marker="o", lw=2.0, color=col, label=f"{lbl} (ECE={cal.get('ece', 0):.3f})")
    ax.set_title("5. Confidence Reliability Diagram (ECE)", fontweight="bold")
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Precision")
    ax.set_xlim(0.2, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 6. TP vs FP Confidence Histogram
    ax = axes[1, 2]
    cal_s = sim_d.get("calibration", {})
    cal_r = real_d.get("calibration", {})
    bins_x = np.linspace(0.05, 0.95, 10)
    tp_h = np.array(cal_r.get("tp_conf_hist", [0] * 10)) + np.array(cal_s.get("tp_conf_hist", [0] * 10))
    fp_h = np.array(cal_r.get("fp_conf_hist", [0] * 10)) + np.array(cal_s.get("fp_conf_hist", [0] * 10))
    ax.bar(bins_x - 0.02, tp_h, width=0.04, color="#16A34A", alpha=0.85, label="TP Count")
    ax.bar(bins_x + 0.02, fp_h, width=0.04, color="#DC2626", alpha=0.85, label="FP Count")
    ax.set_title("6. TP vs FP Confidence Histogram", fontweight="bold")
    ax.set_xlabel("Confidence Bin")
    ax.set_ylabel("Predictions")
    ax.legend(fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for a in axes.flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.suptitle("Deep Diagnostics: PR Curves, Conf/Calibration Sweeps, IoU, Scale Sensitivity & ECE", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_13_pr_f1_iou_size_calibration(new_m: dict[str, Any], val_cal: dict[str, Any] | None, out_path: Path) -> None:
    """Backward-compatible alias for plot_18_pr_f1_iou_size_calibration."""
    plot_18_pr_f1_iou_size_calibration(new_m, val_cal, out_path)


def plot_19_worst_failure_images_audit(new_m: dict[str, Any], out_path: Path) -> None:
    """19: Per-image error summary + Top-10 worst Real & Sim failure images (FN + FP)."""
    _configure_fonts()
    diag = new_m.get("diagnostics", {})
    real_d = diag.get("real_all17", {})
    sim_d = diag.get("sim_17class", {})

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 6.0), dpi=170, gridspec_kw={"width_ratios": [0.85, 1.15, 1.15]})
    fig.patch.set_facecolor("white")

    # 1. Zero-error perfect image rate & mean errors/img
    ax0 = axes[0]
    rs = real_d.get("per_image_error_summary", {})
    ss = sim_d.get("per_image_error_summary", {})
    r_tot = max(1, rs.get("total_images", 1))
    s_tot = max(1, ss.get("total_images", 1))
    r_zero = rs.get("zero_error_images", 0) / r_tot * 100.0
    s_zero = ss.get("zero_error_images", 0) / s_tot * 100.0
    x = np.arange(2)
    ax0.bar(x, [r_zero, s_zero], width=0.5, color=["#F59E0B", "#2563EB"])
    ax0.text(0, r_zero + 2.0, f"{r_zero:.1f}%\n({rs.get('zero_error_images', 0)}/{rs.get('total_images', 0)})\navg={rs.get('mean_errors_per_img', 0):.2f} err/img", ha="center", fontsize=8.3, fontweight="bold")
    ax0.text(1, s_zero + 2.0, f"{s_zero:.1f}%\n({ss.get('zero_error_images', 0)}/{ss.get('total_images', 0)})\navg={ss.get('mean_errors_per_img', 0):.2f} err/img", ha="center", fontsize=8.3, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(["Real Test\n(Ảnh thật)", "Sim Test\n(Mô phỏng)"], fontweight="bold")
    ax0.set_ylim(0, 120)
    ax0.set_ylabel("Tỷ lệ ảnh 0 lỗi hoàn hảo (%)")
    ax0.set_title("1. Tỷ Lệ Ảnh Không Mắc Bất Kỳ Lỗi Nào", fontweight="bold")
    ax0.grid(axis="y", linestyle="--", alpha=0.4)

    def _plot_worst(ax_i: plt.Axes, rows: list[dict[str, Any]], title: str) -> None:
        top = rows[:10][::-1]
        if not top:
            ax_i.text(0.5, 0.5, "No per-image error rows", ha="center", va="center")
            ax_i.set_title(title, fontweight="bold")
            return
        yy = np.arange(len(top))
        fns = [r.get("fn", 0) for r in top]
        fps = [r.get("fp", 0) for r in top]
        eqs = [r.get("equip_fp", 0) for r in top]
        ax_i.barh(yy, fns, height=0.58, color="#EF4444", label="Missed (FN)")
        ax_i.barh(yy, fps, left=fns, height=0.58, color="#F59E0B", label="False Pos (FP)")
        for yi, fn, fp, eq in zip(yy, fns, fps, eqs):
            note = f"FN:{fn} FP:{fp}" + (f" (eq:{eq})" if eq else "")
            ax_i.text(fn + fp + 0.15, yi, note, va="center", fontsize=7.6, fontweight="bold")
        ax_i.set_yticks(yy)
        ax_i.set_yticklabels([str(r.get("image", ""))[:26] for r in top], fontsize=7.6)
        ax_i.set_xlim(0, max(5, max(fn + fp for fn, fp in zip(fns, fps)) * 1.45))
        ax_i.set_xlabel("Tổng số lỗi (FN + FP)")
        ax_i.set_title(title, fontweight="bold")
        ax_i.legend(loc="lower right", fontsize=8.0)
        ax_i.grid(axis="x", linestyle="--", alpha=0.4)

    _plot_worst(axes[1], real_d.get("worst_images", []), "2. Top-10 Ảnh Real Test Sai Nhiều Nhất")
    _plot_worst(axes[2], sim_d.get("worst_images", []), "3. Top-10 Ảnh Sim Test Sai Nhiều Nhất")

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle("Kiểm Toán Lỗi Theo Từng Ảnh (Per-Image Error Distribution & Worst Failure Cases)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_20_system_latency_and_hardware(telemetry: list[dict[str, Any]], new_m: dict[str, Any], out_path: Path) -> None:
    """20: 4-panel hardware/timing profile + inference latency + PyTorch vs ONNX parity."""
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 9.0), dpi=170)
    fig.patch.set_facecolor("white")

    if telemetry:
        eps = [r["epoch"] for r in telemetry]
        t_s = [r["timing"]["train_duration_s"] for r in telemetry]
        v_s = [r["timing"]["val_duration_s"] for r in telemetry]
        axes[0, 0].bar(eps, t_s, color="#3B82F6", label="Train Time (s)")
        axes[0, 0].bar(eps, v_s, bottom=t_s, color="#F59E0B", label="Val Time (s)")
        axes[0, 0].set_title("1. Wall-Clock Time per Epoch (s)", fontweight="bold")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].legend(fontsize=8)
        axes[0, 0].grid(axis="y", linestyle="--", alpha=0.4)

        mem_rss = [r["memory"].get("process_max_rss_mb", 0) for r in telemetry]
        mem_acc = [r["memory"].get("gpu_mem_peak_mb") or r["memory"].get("gpu_mem_allocated_mb") or r["memory"].get("mps_allocated_mb", 0) for r in telemetry]
        axes[0, 1].plot(eps, mem_rss, color="#0F172A", lw=2.0, label="Process Max RSS (MB)")
        axes[0, 1].plot(eps, mem_acc, color="#16A34A", lw=2.0, label="GPU/MPS Peak Mem (MB)")
        axes[0, 1].set_title("2. Memory Footprint Over Training", fontweight="bold")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(True, linestyle="--", alpha=0.4)

    # 3. Inference Latency & FPS
    ax3 = axes[1, 0]
    lat_items = []
    if "latency" in new_m:
        lat_items.append((f"PyTorch ({new_m['latency'].get('device', 'accel')})", new_m["latency"]))
    if "latency_cpu" in new_m:
        lat_items.append(("PyTorch (CPU)", new_m["latency_cpu"]))
    if "onnx_parity" in new_m and "latency" in new_m["onnx_parity"]:
        lat_items.append((f"ONNX ({new_m['onnx_parity']['latency'].get('device', 'cpu')})", new_m["onnx_parity"]["latency"]))

    if lat_items:
        x = np.arange(len(lat_items))
        w = 0.28
        p50 = [d["p50_ms"] for _, d in lat_items]
        p95 = [d["p95_ms"] for _, d in lat_items]
        fps = [d["fps"] for _, d in lat_items]
        ax3.bar(x - w / 2, p50, width=w, color="#2563EB", label="P50 Latency (ms)")
        ax3.bar(x + w / 2, p95, width=w, color="#EF4444", label="P95 Latency (ms)")
        for i, (v50, v95, vf) in enumerate(zip(p50, p95, fps)):
            ax3.text(i, max(v50, v95) + 0.6, f"{v50:.1f}/{v95:.1f}ms\n({vf:.1f} FPS)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax3.set_xticks(x)
        ax3.set_xticklabels([lbl for lbl, _ in lat_items], fontsize=8.8)
        ax3.set_ylim(0, max(10.0, max(p95) * 1.38))
        ax3.set_title("3. Inference Latency (P50 / P95) & FPS", fontweight="bold")
        ax3.legend(fontsize=8)
        ax3.grid(axis="y", linestyle="--", alpha=0.4)

    # 4. PyTorch vs ONNX Accuracy Parity
    ax4 = axes[1, 1]
    op = new_m.get("onnx_parity")
    if op:
        sl = new_m["slices"]
        cats = ["Real 2-Cls\nmAP@50", "Real 2-Cls\nmAP@50-95", "Sim 17-Cls\nmAP@50", "Sim 17-Cls\nmAP@50-95"]
        pt_v = [sl["real_2class"]["mAP50"], sl["real_2class"]["mAP50_95"], sl["sim_17class_custom"]["mAP50"], sl["sim_17class_custom"]["mAP50_95"]]
        ox_v = [op["real_2class"]["mAP50"], op["real_2class"]["mAP50_95"], op["sim_17class_custom"]["mAP50"], op["sim_17class_custom"]["mAP50_95"]]
        xp = np.arange(len(cats))
        ax4.bar(xp - 0.18, pt_v, width=0.36, color="#2563EB", label="PyTorch (.pt)")
        ax4.bar(xp + 0.18, ox_v, width=0.36, color="#16A34A", label="ONNX (.onnx)")
        for i, (pv, ov) in enumerate(zip(pt_v, ox_v)):
            ax4.text(i, max(pv, ov) + 1.5, f"Δ={ov-pv:+.2f}%", ha="center", fontsize=8.0, fontweight="bold")
        ax4.set_xticks(xp)
        ax4.set_xticklabels(cats, fontsize=8.6)
        ax4.set_ylim(0, 114)
        ax4.set_title("4. PyTorch vs ONNX Export Parity Check", fontweight="bold")
        ax4.legend(fontsize=8.3, loc="lower right")
        ax4.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax4.text(0.5, 0.5, "ONNX parity not evaluated in this run", ha="center", va="center")
        ax4.set_title("4. PyTorch vs ONNX Export Parity Check", fontweight="bold")

    for a in axes.flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.suptitle("Hardware, Throughput, Inference Latency & ONNX Export Parity Benchmark", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_14_system_latency_and_hardware(telemetry: list[dict[str, Any]], new_m: dict[str, Any], out_path: Path) -> None:
    """Backward-compatible alias for plot_20_system_latency_and_hardware."""
    plot_20_system_latency_and_hardware(telemetry, new_m, out_path)


def _img_data_uri(img_path: Path) -> str:
    if not img_path.is_file():
        return ""
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(img_path.read_bytes()).decode('ascii')}"


def write_v3_markdown_and_html(
    models: list[tuple[str, dict[str, Any]]],
    run_summary: dict[str, Any],
    audit: dict[str, Any],
    val_cal: dict[str, Any] | None,
    viz_dir: Path,
    md_out: Path,
    html_out: Path,
) -> None:
    """Write standalone offline HTML dashboard (with Layperson + Technical tabs) and Markdown summary."""
    new_m = models[-1][1]
    sl = new_m["slices"]
    r2 = sl["real_2class"]
    r17 = sl.get("real_all17_unfiltered", r2)
    runi = sl.get("real_person_unified", {})
    s17 = sl["sim_17class_custom"]
    s17_off = sl.get("sim_17class_official_val", {})
    ext_hp = sl.get("ext_hospital_person_person_unified", {})
    ext_gs = sl.get("ext_giam_sat_person_unified", {})
    hp = run_summary.get("hyperparams", {})
    eq_thr: float | dict[int, float] = 0.25
    if val_cal:
        pc_map = val_cal.get("recommended_per_class_equip_conf")
        if isinstance(pc_map, dict) and pc_map:
            eq_thr = {int(k): float(v) for k, v in pc_map.items()}
        else:
            eq_thr = float(val_cal.get("recommended_equip_conf", 0.25))

    md_lines = [
        "# Báo Cáo Kết Quả Toàn Diện YOLO26n v3 (2-Stage Protected COCO · 20 Biểu Đồ)",
        "",
        f"- **Checkpoint xuất xưởng:** `{run_summary.get('selected_checkpoint', '')}` (`{run_summary.get('selected_checkpoint_mb', 0)} MB`, stripped)",
        f"- **Chiến lược bảo vệ COCO:** Stage-1 Freeze `{hp.get('backbone_freeze_epochs', 10)}` ep (layers `0..{hp.get('backbone_layers', 11) - 1}`) → Stage-2 Differential LR `{hp.get('backbone_lr_mult', 0.2)}×`, `warmup_bias_lr=0.0`, `box={hp.get('box', 7.5)}`, `cls={hp.get('cls', 0.5)}`, `dfl={hp.get('dfl', 1.5)}`",
        f"- **Huấn luyện & Early Stop (0% rò rỉ Test):** Tối đa `{hp.get('epochs_max', 100)}` ep · Chạy thực tế `{hp.get('epochs_ran', '-')}` ep · Best Epoch `{run_summary.get('selected_epoch', '-')}` · `{run_summary.get('stop_reason', '')}`",
        f"- **Calibration trên Val:** `person_conf = 0.25`, `equip_conf = {eq_thr}` (chỉ áp ở operating point — PR-curve giữ đủ `conf >= 0.001`)",
        f"- **Real 2-Class (`Test_V1_Frozen`, 42 imgs):** `mAP@50 = {r2['mAP50']:.2f}%` · `mAP@50-95 = {r2['mAP50_95']:.2f}%` · `patient = {r2['per_class']['patient']['mAP50']:.2f}%` · `doctor = {r2['per_class']['doctor']['mAP50']:.2f}%`",
        f"- **Real Person Unified:** `mAP@50 = {runi.get('mAP50', 0):.2f}%` · **Real All-17 Unfiltered:** `op_P = {r17['op_precision']:.2f}%`, `op_F1 = {r17['op_f1']:.2f}%`, `Equip FPs = {r17['equipment_fp_count']}`",
        f"- **Sim 17-Class (`884` imgs):** Custom `mAP@50 = {s17['mAP50']:.2f}%` / `mAP@50-95 = {s17['mAP50_95']:.2f}%`" + (f" · Official Val `mAP@50 = {s17_off['mAP50']:.2f}%`" if s17_off else ""),
        f"- **External CCTV Zero-Shot:** `hospital_person (226 imgs) = {ext_hp.get('mAP50', 0):.2f}%` · `giam_sat (119 imgs, fixed poly) = {ext_gs.get('mAP50', 0):.2f}%`",
        "",
        "## Nhóm A — Biểu Đồ Cho Người Không Có Context (01..08)",
    ]
    for tier, fname, title, desc in V3_FIGURE_CATALOG:
        if tier == "A":
            md_lines.extend([f"### {title}", desc, f"![{title}](visualizations_v3/{fname})", ""])
    md_lines.append("## Nhóm B — Phân Tích Chuyên Sâu Từ Toàn Bộ Logs Train / Val / Test (09..20)")
    for tier, fname, title, desc in V3_FIGURE_CATALOG:
        if tier == "B":
            md_lines.extend([f"### {title}", desc, f"![{title}](visualizations_v3/{fname})", ""])

    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    def card_html(fname: str, title: str, desc: str) -> str:
        uri = _img_data_uri(viz_dir / fname)
        body = (
            f'<img src="{uri}" alt="{html.escape(title)}" onclick="openZoom(this.src)" />'
            if uri
            else f"<p><em>(Chưa có ảnh {html.escape(fname)})</em></p>"
        )
        return (
            f'<div class="card"><h2>{html.escape(title)}</h2>'
            f'<p class="desc">{html.escape(desc)}</p>{body}</div>'
        )

    tab_lay = "\n".join(card_html(f, t, d) for tr, f, t, d in V3_FIGURE_CATALOG if tr == "A" and f.endswith(".png"))
    tab_gal = "\n".join(card_html(f, t, d) for tr, f, t, d in V3_FIGURE_CATALOG if tr == "A" and f.endswith(".jpg"))
    tab_train = "\n".join(card_html(f, t, d) for tr, f, t, d in V3_FIGURE_CATALOG if tr == "B" and f[:2] in {"09", "10", "11", "12", "13", "20"})
    tab_test = "\n".join(card_html(f, t, d) for tr, f, t, d in V3_FIGURE_CATALOG if tr == "B" and f[:2] in {"14", "15", "16", "17", "18", "19"})

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>YOLO26n v3 — Báo Cáo 20 Biểu Đồ Toàn Diện (Zero-Context & Deep ML Logs)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f6f8fb; color: #0f172a; margin: 0; }}
    .wrap {{ max-width: 1280px; margin: 0 auto; padding: 26px 20px 60px; }}
    .hero {{ background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%); color: #fff; padding: 26px 30px; border-radius: 16px; margin-bottom: 20px; }}
    .hero h1 {{ margin: 0 0 8px; font-size: 24px; }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }}
    .tab-btn {{ padding: 10px 16px; border: 1px solid #cbd5e1; background: #fff; border-radius: 999px; cursor: pointer; font-weight: 700; font-size: 13.5px; }}
    .tab-btn.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 20px 22px; margin-bottom: 18px; }}
    .card h2 {{ margin: 0 0 6px; font-size: 18px; color: #0f172a; }}
    .card .desc {{ margin: 0 0 12px; color: #475569; font-size: 13.5px; line-height: 1.5; }}
    .card img {{ width: 100%; height: auto; border-radius: 10px; border: 1px solid #e2e8f0; cursor: zoom-in; }}
    .lightbox {{ position: fixed; inset: 0; background: rgba(15, 23, 42, 0.92); display: none; align-items: center; justify-content: center; z-index: 9999; }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{ max-width: 96vw; max-height: 92vh; border-radius: 8px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>YOLO26n Hospital Robot Perception v3 — 20-Chart Diagnostic Report</h1>
      <p>Real 2-Cls mAP@50: <strong>{r2['mAP50']:.2f}%</strong> · Person Unified: <strong>{runi.get('mAP50', 0):.2f}%</strong> · Real Equip FPs: <strong>{r17['equipment_fp_count']}</strong> · Sim 17-Cls mAP@50: <strong>{s17['mAP50']:.2f}%</strong> · Best Ep <strong>{run_summary.get('selected_epoch', '-')}/{hp.get('epochs_max', 100)}</strong></p>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab(event, 't-lay')">1. Tổng Quan Cho Người Mới (01–05)</button>
      <button class="tab-btn" onclick="switchTab(event, 't-train')">2. Nhật Ký Train / Val / Backbone & Phần Cứng (09–13, 20)</button>
      <button class="tab-btn" onclick="switchTab(event, 't-test')">3. Benchmark Test & Chẩn Đoán Lỗi Sâu (14–19)</button>
      <button class="tab-btn" onclick="switchTab(event, 't-gal')">4. Ảnh Đối Chứng Thực Tế Trước/Sau (06–08)</button>
    </div>
    <div id="t-lay" class="tab-panel active">{tab_lay}</div>
    <div id="t-train" class="tab-panel">{tab_train}</div>
    <div id="t-test" class="tab-panel">{tab_test}</div>
    <div id="t-gal" class="tab-panel">{tab_gal}</div>
  </div>
  <div id="lightbox" class="lightbox" onclick="this.classList.remove('open')"><img id="lb-img" src="" /></div>
  <script>
    function openZoom(s) {{ document.getElementById('lb-img').src = s; document.getElementById('lightbox').classList.add('open'); }}
    function switchTab(e, id) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      e.currentTarget.classList.add('active');
      document.getElementById(id).classList.add('active');
    }}
  </script>
</body>
</html>
"""
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html_doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v3 dual-audience 20-chart visualizations and reports")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--test-json", required=True, type=Path)
    parser.add_argument("--merged-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26_v3")
    parser.add_argument("--val-cal-json", type=Path, default=None)
    parser.add_argument("--new-ckpt", required=True, type=Path)
    parser.add_argument("--viz-dir", type=Path, default=VIZ_V3_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    from scripts.eval.eval_hospital_merged import resolve_device

    dev = resolve_device(args.device)
    telemetry = _load_jsonl(args.run_dir / "training_telemetry.jsonl")
    run_summary = _load_json(args.run_dir / "val_selection_summary.json")
    audit = _load_json(args.merged_dir / "dataset_audit_report.json")
    val_cal = _load_json(args.val_cal_json) if (args.val_cal_json and args.val_cal_json.is_file()) else None
    new_m = _load_json(args.test_json)

    models_list: list[tuple[str, dict[str, Any]]] = []
    for lbl, p in [
        ("YOLO26n\nCOCO gốc", RESULTS_DIR / "baseline_pretrained_yolo26n_640.json"),
        ("Hospital\nv6 (cũ)", RESULTS_DIR / "baseline_hospital_v6_640.json"),
        ("Hospital\nv7-Boost", RESULTS_DIR / "baseline_hospital_v7_boost_640.json"),
        ("Phase 2\nE4 cũ", RESULTS_DIR / "phase2_champion_test_640.json"),
    ]:
        if p.is_file():
            models_list.append((lbl, _load_json(p)))
    models_list.append(("YOLO26n v3\n(Mới)", new_m))

    viz = args.viz_dir
    # Tier A (01..08)
    plot_01_story_what_changed(models_list, run_summary, viz / "01_story_what_changed_infographic.png")
    plot_02_data_recipe_and_quarantine(audit, viz / "02_data_recipe_and_quarantine.png")
    plot_03_layperson_scorecard(new_m, viz / "03_layperson_accuracy_scorecard.png")
    plot_04_training_journey_plain_story(telemetry, run_summary, viz / "04_training_journey_plain_story.png")
    plot_05_real_vs_sim_tradeoff(models_list, viz / "05_layperson_real_vs_sim_tradeoff.png")

    gal_specs = [
        ("YOLO26n gốc", REPO_ROOT / "models" / "yolo26n" / "yolo26n.pt", True),
        ("v7-Boost cũ", REPO_ROOT / "models" / "yolo26n_hospital_robot_v7_boost" / "yolo26n_hospital_robot_v7_boost_best.pt", False),
        ("E4 cũ", REPO_ROOT / "models" / "yolo26n_hospital_merged_v2" / "yolo26n_hospital_merged_v2_best.pt", False),
        ("V3 Mới", args.new_ckpt, False),
    ]
    eq_thr: float | dict[int, float] = 0.25
    if val_cal:
        pc_map = val_cal.get("recommended_per_class_equip_conf")
        if isinstance(pc_map, dict) and pc_map:
            eq_thr = {int(k): float(v) for k, v in pc_map.items()}
        else:
            eq_thr = float(val_cal.get("recommended_equip_conf", 0.25))
    build_multi_model_gallery(gal_specs, args.merged_dir / "test" / "images", "pub_", viz / "06_gallery_real_before_after.jpg", args.imgsz, dev, 4, eq_thr)
    build_multi_model_gallery(gal_specs, args.merged_dir / "test_hospital_person_cctv_external" / "images", "", viz / "07_gallery_cctv_before_after.jpg", args.imgsz, dev, 4, eq_thr)
    build_multi_model_gallery(gal_specs, args.merged_dir / "test" / "images", "sim_", viz / "08_gallery_sim_before_after.jpg", args.imgsz, dev, 4, eq_thr)

    # Tier B (09..20)
    plot_09_train_loss_and_e2e_dynamics(telemetry, run_summary, viz / "09_train_loss_and_e2e_dynamics.png")
    plot_10_optimization_backbone_protection(telemetry, run_summary, viz / "10_optimization_backbone_protection.png")
    plot_11_val_trajectory_and_early_stop(telemetry, run_summary, viz / "11_val_trajectory_and_early_stop.png")
    plot_12_val_diagnostics_over_epochs(telemetry, run_summary, viz / "12_val_diagnostics_over_epochs.png")
    plot_13_sim_17cls_epoch_heatmap(telemetry, run_summary, viz / "13_sim_17cls_epoch_heatmap.png")
    plot_14_test_milestone_comparison(models_list, viz / "14_test_milestone_comparison.png")
    plot_15_test_sim_17cls_per_class_delta(models_list, viz / "15_test_sim_17cls_per_class_delta.png")
    plot_16_test_real_patient_doctor_deepdive(models_list, viz / "16_test_real_patient_doctor_deepdive.png")
    plot_17_confusion_and_error_taxonomy(new_m, viz / "17_confusion_matrices_and_error_taxonomy.png")
    plot_18_pr_f1_iou_size_calibration(new_m, val_cal, viz / "18_pr_f1_iou_size_calibration.png")
    plot_19_worst_failure_images_audit(new_m, viz / "19_worst_failure_images_audit.png")
    plot_20_system_latency_and_hardware(telemetry, new_m, viz / "20_system_latency_and_hardware.png")

    write_v3_markdown_and_html(
        models_list,
        run_summary,
        audit,
        val_cal,
        viz,
        RESULTS_DIR / "hospital_merged_benchmark_v3.md",
        RESULTS_DIR / "hospital_merged_report_v3.html",
    )
    print(f"✅ Generated all 20 v3 visualizations, Markdown & HTML dashboard in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
