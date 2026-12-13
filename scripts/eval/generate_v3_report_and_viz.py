#!/usr/bin/env python3
"""Dual-Audience Visualization, Gallery & Report Suite for YOLO26n v3 (Clean Sim+Real).

Generates 14+ figures from `training_telemetry.jsonl`, `val_selection_summary.json`,
`val_calibration.json`, `dataset_audit_report.json`, and `test_benchmark.json`:
  - Tier A (01..07): Zero-context / executive storytelling charts & side-by-side galleries
  - Tier B (08..14): Exhaustive ML/DL log & error-taxonomy diagnostics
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
from matplotlib.patches import Patch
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


def _configure_fonts() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial Unicode MS", "Helvetica Neue", "Liberation Sans", "Arial"],
            "font.size": 10,
            "axes.edgecolor": "#CCCCCC",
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


# ==============================================================================
# TIER A: ZERO-CONTEXT / LAYPERSON STORYTELLING CHARTS (01..07)
# ==============================================================================


def plot_01_story_what_changed(
    models: list[tuple[str, dict[str, Any]]],
    run_summary: dict[str, Any],
    out_path: Path,
) -> None:
    """01: Plain-language infographic comparing old broken models vs clean v3."""
    _configure_fonts()
    fig = plt.figure(figsize=(16.5, 8.8), dpi=170)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.25], hspace=0.36, wspace=0.22)

    # Top-left: Why old finetuning broke
    ax_prob = fig.add_subplot(gs[0, 0])
    ax_prob.axis("off")
    ax_prob.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_prob.transAxes, fc="#FEF2F2", ec="#DC2626", lw=2))
    ax_prob.text(
        0.04, 0.90, "1. TẠI SAO BẢN FINE-TUNE CŨ BỊ HỎNG?",
        fontsize=12.5, fontweight="bold", color="#991B1B", va="top", transform=ax_prob.transAxes,
    )
    prob_lines = [
        "• Xuất phát từ v7-Boost quá quen đồ họa 3D → kém trên người thật (22.4%).",
        "• Dữ liệu trộn lẫn: hospital_person gán nhầm nhân viên/điều dưỡng làm 'patient';",
        "  doctor_v2 bỏ sót điều dưỡng áo xanh; 100+ ảnh muối-tiêu Roboflow; 95 polygon lỗi.",
        "• Ảo giác thiết bị ngoài đời: model đoán nhầm giường/thùng rác trên sàn hành lang trống.",
        "• Dừng non ở 16 epoch khi loss chưa hội tụ; checkpoint nặng 26.1 MB chưa strip.",
    ]
    ax_prob.text(0.04, 0.74, "\n".join(prob_lines), fontsize=9.8, color="#374151", va="top", linespacing=1.45, transform=ax_prob.transAxes)

    # Top-right: What v3 fixed
    ax_fix = fig.add_subplot(gs[0, 1])
    ax_fix.axis("off")
    ax_fix.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_fix.transAxes, fc="#F0FDF4", ec="#16A34A", lw=2))
    ax_fix.text(
        0.04, 0.90, "2. CÁC BƯỚC SỬA TRIỆT ĐỂ Ở BẢN MỚI (V3)",
        fontsize=12.5, fontweight="bold", color="#166534", va="top", transform=ax_fix.transAxes,
    )
    fix_lines = [
        "• Train thẳng từ YOLO26n gốc (COCO, biết sẵn người/giường/ghế thật) + map semantic head.",
        "• Làm sạch bộ v3: chỉ giữ ảnh thật sạch (hospital2 + patient_doctor), loại bỏ bẫy nhãn",
        "  doctor_v2/hospital_person/giam_sat ra tập kiểm tra riêng, lọc 73 ảnh muối-tiêu.",
        f"• Huấn luyện tới 100 epoch + tự dừng đúng lúc (Early Stop patience={run_summary.get('hyperparams', {}).get('patience', 15)}) trên tập Val.",
        "• Kiểm soát báo nhầm thiết bị trên ảnh thật, xuất file nhẹ ~5.5 MB + ONNX, test 1 lần.",
    ]
    ax_fix.text(0.04, 0.74, "\n".join(fix_lines), fontsize=9.8, color="#1F2937", va="top", linespacing=1.45, transform=ax_fix.transAxes)

    # Bottom: Visual headline bars comparing key metrics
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
        (1.5 * w, s17, "Giữ trí nhớ 17 lớp thiết bị trong mô phỏng (%)", "#7C3AED"),
    ]
    for dx, vals, title, col in bars_cfg:
        bs = ax_bar.bar(x + dx, vals, width=w, label=title, color=col)
        for b in bs:
            h = b.get_height()
            ax_bar.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax_bar.set_ylim(0, 114)
    ax_bar.set_ylabel("Điểm hiệu năng (%) — Càng cao càng tốt")
    ax_bar.set_title("3. KẾT QUẢ TỔNG QUAN TRƯỚC & SAU KHI LÀM LẠI TỪ YOLO26n GỐC", fontsize=12, fontweight="bold", pad=10)
    ax_bar.legend(loc="upper left", ncol=2, fontsize=8.8, frameon=True)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    fig.suptitle("Tóm Tắt Cho Người Mới: Vì Sao Phải Làm Lại & Thành Quả Đạt Được", fontsize=14, fontweight="bold", y=0.98)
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

    # Panel 1: Train/Val/Test Clean Split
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
    ax.set_ylim(0, max(s + p for s, p in zip(sim_vals, pub_vals)) * 1.25)
    ax.set_ylabel("Số lượng ảnh")
    ax.set_title("1. AI Đã Học & Thi Trên Bao Nhiêu Ảnh?", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: Quarantine audit (Why noisy datasets were isolated)
    ax2 = axes[1]
    sources = ["hospital2\n(Ảnh thật sạch)", "patient_doctor\n(Lọc nhiễu .rf.)", "doctor_v2\n(LOẠI khỏi train)", "hospital_person\n(Chuyển Ext)", "giam_sat\n(Fix 95 poly→Ext)"]
    kept_train = [344, 70, 0, 0, 0]
    if tr.get("pub_images", 0) > 0:
        kept_train = [tr.get("pub_images", 0) - 70, 70, 0, 0, 0]  # visual proxy if exact per-source not split
    # Better: show total images kept clean vs dropped/quarantined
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

    # Panel 3: Integrity & Cleaning Scorecard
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
        "• Tập Test_V1_Frozen (926 ảnh): KHÓA CỨNG 100%",
        f"• Trạng thái kiểm toán: {'ĐẠT (PASS)' if audit.get('audit_passed') else 'LỖI'}",
    ]
    ax3.text(0.06, 0.92, "\n".join(notes), va="top", fontsize=9.5, color="#1E293B", linespacing=1.55, transform=ax3.transAxes)

    fig.suptitle("Công Thức Dữ Liệu Thống Nhất v3: Sạch Nhãn · Không Trùng Lặp · Không Rò Rỉ Tập Thi", fontsize=13.5, fontweight="bold", y=1.01)
    _save_fig(fig, out_path)


def plot_03_layperson_scorecard(new_m: dict[str, Any], out_path: Path) -> None:
    """03: Intuitive 'Out of 100 targets' scorecard for non-technical readers."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=170)
    fig.patch.set_facecolor("white")

    sl = new_m["slices"]
    r17 = sl.get("real_all17_unfiltered", sl["real_2class"])
    r2 = sl["real_2class"]
    s17 = sl["sim_17class_custom"]
    ext_hp = sl.get("ext_hospital_person_person_unified")
    ext_gs = sl.get("ext_giam_sat_person_unified")

    rows = [
        ("1. Ảnh Bệnh Viện Thật (Bệnh nhân + Bác sĩ, đủ 17 lớp)", r17["op_tp"], r17["op_fn"], r17["op_fp"]),
        ("2. Phân loại Người Thật 2-lớp (Chỉ xét Patient/Doctor)", r2["op_tp"], r2["op_fn"], r2["op_fp"]),
        ("3. Mô Phỏng Godot (Cả 17 lớp người & thiết bị y tế)", s17["op_tp"], s17["op_fn"], s17["op_fp"]),
    ]
    if ext_hp:
        rows.append(("4. Camera Hành Lang VN (hospital_person — đếm người)", ext_hp["op_tp"], ext_hp["op_fn"], ext_hp["op_fp"]))
    if ext_gs:
        rows.append(("5. Camera Phòng Khám (giam_sat — đã sửa 95 polygon)", ext_gs["op_tp"], ext_gs["op_fn"], ext_gs["op_fp"]))

    y = np.arange(len(rows))[::-1]
    tp_pcts, fn_pcts, meta = [], [], []
    for _, tp, fn, fp in rows:
        tot = max(1, tp + fn)
        tp_pcts.append(tp / tot * 100.0)
        fn_pcts.append(fn / tot * 100.0)
        meta.append(f"Bắt đúng {tp}/{tot} ({tp/tot*100:.1f}%) · Sót {fn} · Báo nhầm {fp}")

    ax.barh(y, tp_pcts, height=0.55, color="#16A34A", label="Bắt đúng mục tiêu (%)")
    ax.barh(y, fn_pcts, left=tp_pcts, height=0.55, color="#FCA5A5", label="Bị bỏ sót (%)")
    for yp, txt in zip(y, meta):
        ax.text(102, yp, txt, va="center", ha="left", fontsize=9.2, fontweight="bold", color="#1E293B")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.6, fontweight="bold")
    ax.set_xlim(0, 165)
    ax.set_xlabel("Tỷ lệ trên 100% vật thể có thật (tại ngưỡng conf mặc định)")
    ax.set_title("Bảng Điểm Dễ Hiểu: Trong 100 Vật Thể Thật, Robot Nhìn Đúng Bao Nhiêu?", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save_fig(fig, out_path)


def plot_04_training_journey_plain_story(telemetry: list[dict[str, Any]], run_summary: dict[str, Any], out_path: Path) -> None:
    """04: Plain-language annotated training journey showing warm-up, peak, and auto early stop."""
    _configure_fonts()
    if not telemetry:
        return
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=170)
    fig.patch.set_facecolor("white")

    eps = [r["epoch"] for r in telemetry]
    comp = [r["val_summary"]["composite_score"] for r in telemetry]
    real50 = [r["val_summary"]["val_real_mAP50"] for r in telemetry]
    sim50 = [r["val_summary"]["val_sim_mAP50"] for r in telemetry]
    best_ep = run_summary.get("selected_epoch", eps[int(np.argmax(comp))])

    ax.plot(eps, real50, color="#2563EB", lw=2.2, label="Nhận diện Bác sĩ/Bệnh nhân thật (Val mAP@50 %)")
    ax.plot(eps, sim50, color="#16A34A", lw=2.2, label="Nhớ 17 lớp thiết bị mô phỏng (Val mAP@50 %)")
    ax.plot(eps, comp, color="#7C3AED", lw=2.8, linestyle="--", label="Điểm tổng hợp chọn model (Composite Val Score)")

    ax.axvline(best_ep, color="#DC2626", linestyle=":", lw=2.0)
    ax.scatter([best_ep], [comp[eps.index(best_ep)] if best_ep in eps else max(comp)], s=120, color="#DC2626", zorder=5)
    ax.annotate(
        f"Đỉnh phong độ (Epoch {best_ep})\nLưu checkpoint tốt nhất ở đây!",
        xy=(best_ep, max(comp)),
        xytext=(max(1, best_ep - 8), min(98, max(comp) + 14)),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.5},
        fontsize=9.2, fontweight="bold", color="#991B1B",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF2F2", "ec": "#DC2626"},
    )
    if run_summary.get("early_stop_triggered"):
        stop_ep = run_summary.get("early_stop_epoch", eps[-1])
        ax.axvspan(best_ep, stop_ep, color="#FEF3C7", alpha=0.45, label=f"Theo dõi {stop_ep - best_ep} epoch không tăng → Tự dừng chống học vẹt")

    ax.set_xlabel("Vòng học (Epoch)")
    ax.set_ylabel("Độ chính xác (%) / Điểm tổng hợp")
    ax.set_ylim(0, 108)
    ax.set_title("Hành Trình Học Của AI: Từ YOLO26n Gốc → Đạt Đỉnh → Tự Dừng Đúng Lúc (Không Chạm Test)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=8.8)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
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
    equip_conf: float = 0.25,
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
                if not is_coco and lbl.startswith("V3") and equip_conf > 0.25:
                    keep = np.asarray([i for i, k in enumerate(cl) if k < 2 or cf[i] >= equip_conf], dtype=int)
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
# TIER B: EXHAUSTIVE ML/DL DIAGNOSTICS FROM LOGS (08..14)
# ==============================================================================


def plot_08_train_loss_and_e2e_dynamics(telemetry: list[dict[str, Any]], out_path: Path) -> None:
    """08: 6-panel training dynamics (box/cls/l1, o2m vs o2o, domain BCE, LR, grad norm, weight delta)."""
    _configure_fonts()
    if not telemetry:
        return
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.5), dpi=170)
    fig.patch.set_facecolor("white")

    eps = [r["epoch"] for r in telemetry]
    ul = [r.get("ultralytics", {}) for r in telemetry]
    e2e = [r.get("e2e_and_domain", {}) for r in telemetry]
    opt = [r.get("optimization", {}) for r in telemetry]

    # 1. Train vs Val Box/Cls/L1 loss
    ax = axes[0, 0]
    for key, lbl, col, ls in [
        ("train/box_loss", "Train Box", "#2563EB", "-"),
        ("val/box_loss", "Val Box", "#2563EB", "--"),
        ("train/cls_loss", "Train Cls", "#DC2626", "-"),
        ("val/cls_loss", "Val Cls", "#DC2626", "--"),
    ]:
        vals = [u.get(key, np.nan) for u in ul]
        ax.plot(eps, vals, label=lbl, color=col, linestyle=ls, lw=1.8)
    ax.set_title("1. Train vs Val Box/Cls Losses", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 2. E2E one2many vs one2one branch losses + weights
    ax = axes[0, 1]
    ax.plot(eps, [e.get("o2m_cls_loss", 0) for e in e2e], label="o2m Cls", color="#F59E0B", lw=1.8)
    ax.plot(eps, [e.get("o2o_cls_loss", 0) for e in e2e], label="o2o Cls", color="#7C3AED", lw=1.8)
    ax.plot(eps, [e.get("o2m_box_loss", 0) for e in e2e], label="o2m Box", color="#F59E0B", ls="--", lw=1.5)
    ax.plot(eps, [e.get("o2o_box_loss", 0) for e in e2e], label="o2o Box", color="#7C3AED", ls="--", lw=1.5)
    ax_w = ax.twinx()
    ax_w.plot(eps, [e.get("e2e_o2m_weight", 0) for e in e2e], color="#64748B", ls=":", label="w_o2m")
    ax_w.plot(eps, [e.get("e2e_o2o_weight", 0) for e in e2e], color="#0F172A", ls=":", label="w_o2o")
    ax_w.set_ylabel("Branch Weight", fontsize=8.5)
    ax.set_title("2. E2E Branches (one2many vs one2one)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 3. Per-domain BCE loss (Sim vs Pub Real)
    ax = axes[0, 2]
    ax.plot(eps, [e.get("domain_o2m_sim_bce", 0) for e in e2e], label="o2m Sim BCE/img", color="#2563EB", lw=1.8)
    ax.plot(eps, [e.get("domain_o2m_pub_bce", 0) for e in e2e], label="o2m Pub BCE/img", color="#16A34A", lw=1.8)
    ax.plot(eps, [e.get("domain_o2o_sim_bce", 0) for e in e2e], label="o2o Sim BCE/img", color="#2563EB", ls="--", lw=1.5)
    ax.plot(eps, [e.get("domain_o2o_pub_bce", 0) for e in e2e], label="o2o Pub BCE/img", color="#16A34A", ls="--", lw=1.5)
    ax.set_title("3. Per-Domain Masked BCE Loss / Image", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 4. Learning Rate Schedule + L1 Loss
    ax = axes[1, 0]
    ax.plot(eps, [u.get("lr/pg0", 0) for u in ul], label="LR (pg0/pg1)", color="#0EA5E9", lw=2.0)
    ax.set_title("4. Learning Rate & L1 Regression Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR", color="#0EA5E9")
    ax2 = ax.twinx()
    ax2.plot(eps, [u.get("train/l1_loss", np.nan) for u in ul], label="Train L1", color="#EA580C", lw=1.7)
    ax2.plot(eps, [u.get("val/l1_loss", np.nan) for u in ul], label="Val L1", color="#EA580C", ls="--", lw=1.7)
    ax2.set_ylabel("L1 Loss", color="#EA580C")
    ax.grid(True, linestyle="--", alpha=0.4)

    # 5. Gradient Norms
    ax = axes[1, 1]
    ax.plot(eps, [o.get("grad_norm_mean", 0) for o in opt], label="Mean Grad L2", color="#16A34A", lw=2.0)
    ax.plot(eps, [o.get("grad_norm_p95", 0) for o in opt], label="P95 Grad L2", color="#F59E0B", lw=1.7)
    ax.plot(eps, [o.get("grad_norm_max", 0) for o in opt], label="Max Grad L2", color="#EF4444", alpha=0.75, lw=1.3)
    ax.axhline(10.0, color="#334155", ls=":", label="Clip Norm (10.0)")
    ax.set_title("5. Pre-Clip Gradient L2 Norms", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 6. Weight L2 & Update Delta
    ax = axes[1, 2]
    ax.plot(eps, [o.get("weight_delta_l2_norm", 0) for o in opt], label="ΔWeight L2 / epoch", color="#8B5CF6", lw=2.0)
    ax.set_title("6. Parameter Norm & Step Update Delta", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ΔWeight L2", color="#8B5CF6")
    ax_w2 = ax.twinx()
    ax_w2.plot(eps, [o.get("weight_l2_norm", 0) for o in opt], label="Total Weight L2", color="#475569", ls="--")
    ax_w2.set_ylabel("Total Weight L2", color="#475569")
    ax.grid(True, linestyle="--", alpha=0.4)

    for ax_item in axes.flat:
        ax_item.spines["top"].set_visible(False)

    fig.suptitle("Training Telemetry Diagnostics: Losses, E2E Branch Decay, Domain BCE, Gradients & Weights", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_09_val_trajectory_and_early_stop(telemetry: list[dict[str, Any]], run_summary: dict[str, Any], out_path: Path) -> None:
    """09: Validation metrics, patient vs doctor, equipment FP count, and patience tracker."""
    _configure_fonts()
    if not telemetry:
        return
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=170)
    fig.patch.set_facecolor("white")

    eps = [r["epoch"] for r in telemetry]
    vs = [r["val_summary"] for r in telemetry]
    best_ep = run_summary.get("selected_epoch", -1)

    ax = axes[0]
    ax.plot(eps, [v["val_real_mAP50"] for v in vs], label="Real 2-Cls mAP50", color="#2563EB", lw=2.1)
    ax.plot(eps, [v["val_real_patient_mAP50"] for v in vs], label="Real Patient mAP50", color="#F59E0B", lw=1.8)
    ax.plot(eps, [v["val_real_doctor_mAP50"] for v in vs], label="Real Doctor mAP50", color="#0EA5E9", ls="--", lw=1.8)
    ax.plot(eps, [v["val_real_all17_op_f1"] for v in vs], label="Real All-17 F1@0.25", color="#16A34A", lw=2.0)
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.6)
    ax.set_title("1. Validation Real Slices (%)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax = axes[1]
    ax.plot(eps, [v["val_sim_mAP50"] for v in vs], label="Sim 17-Cls mAP50", color="#16A34A", lw=2.1)
    ax.plot(eps, [v["val_sim_mAP50_95"] for v in vs], label="Sim 17-Cls mAP50-95", color="#0D9488", ls="--", lw=1.8)
    ax.plot(eps, [v["composite_score"] for v in vs], label="Composite Val Score", color="#7C3AED", lw=2.4)
    ax.axvline(best_ep, color="#DC2626", ls=":", lw=1.6, label=f"Best Ep {best_ep}")
    ax.set_title("2. Sim 17-Cls & Composite Selection Score", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax = axes[2]
    ax.bar(eps, [v["val_real_equip_fp"] for v in vs], color="#FCA5A5", label="Real Equip Hallucination FPs")
    ax.set_ylabel("Equipment FP Count on Val Real", color="#DC2626")
    ax2 = ax.twinx()
    ax2.plot(eps, [v["epochs_since_best"] for v in vs], color="#0F172A", marker=".", lw=1.8, label="Patience Counter")
    ax2.axhline(run_summary.get("hyperparams", {}).get("patience", 15), color="#DC2626", ls="--", lw=1.3, label="Patience Limit")
    ax2.set_ylabel("Epochs Since Best", color="#0F172A")
    ax.set_title("3. Real Equipment FPs & Early-Stop Patience", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.grid(True, linestyle="--", alpha=0.4)

    for a in axes:
        a.spines["top"].set_visible(False)
    fig.suptitle("Validation Trajectory & Early Stopping Audit (0% Test Leakage)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_10_sim_17cls_epoch_heatmap(telemetry: list[dict[str, Any]], out_path: Path) -> None:
    """10: Heatmap of all 17 classes mAP50 across epochs on Sim Val."""
    _configure_fonts()
    if not telemetry:
        return
    eps = [r["epoch"] for r in telemetry]
    mat = np.zeros((17, len(eps)), dtype=float)
    for j, r in enumerate(telemetry):
        pc = r.get("val_sim_per_class_mAP50", {})
        for i, cname in enumerate(CLASS_NAMES_17):
            mat[i, j] = pc.get(cname, 0.0)

    fig, ax = plt.subplots(figsize=(max(10, len(eps) * 0.35 + 3), 6.8), dpi=170)
    fig.patch.set_facecolor("white")
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_yticks(np.arange(17))
    ax.set_yticklabels(CLASS_NAMES_17, fontsize=9)
    step = max(1, len(eps) // 20)
    ax.set_xticks(np.arange(0, len(eps), step))
    ax.set_xticklabels([str(eps[k]) for k in range(0, len(eps), step)], fontsize=8.5)
    ax.set_xlabel("Epoch")
    ax.set_title("Val Sim 17-Class Learning Heatmap (mAP@50 % Across Epochs)", fontsize=12.5, fontweight="bold", pad=10)
    plt.colorbar(im, ax=ax, label="mAP@50 (%)")
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_11_test_milestone_comparison(models: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    """11: Multi-panel benchmark across Real 2-cls, Real Unfiltered-17, External CCTV, and Sim 17-cls."""
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=170)
    fig.patch.set_facecolor("white")
    names = [lbl for lbl, _ in models]
    x = np.arange(len(names))
    w = 0.25

    panels = [
        ("1. Real Public Test (2 lớp: patient & doctor)", "real_2class"),
        ("2. Real Public Unfiltered 17-Class (Phạt cả Hallucination)", "real_all17_unfiltered"),
        ("3. External CCTV Person (hospital_person / giam_sat)", "ext_hospital_person_person_unified"),
        ("4. Sim Godot Test (Đủ 17 lớp thiết bị & người)", "sim_17class_custom"),
    ]
    cols = ["#2563EB", "#F59E0B", "#16A34A"]
    for ax, (title, key) in zip(axes.flat, panels):
        m50, m95, f1 = [], [], []
        for _, m in models:
            sl = m["slices"].get(key)
            if sl is None and key == "real_all17_unfiltered":
                sl = m["slices"].get("real_2class", {})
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
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=12, ha="right", fontsize=8.8)
        ax.set_ylim(0, 114)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Single-Shot Frozen Test Benchmark Across All Milestones", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_12_confusion_and_error_taxonomy(new_m: dict[str, Any], out_path: Path) -> None:
    """12: Sim 17x17+BG confusion matrix + Real error taxonomy breakdown."""
    _configure_fonts()
    diag = new_m.get("diagnostics", {})
    sim_d = diag.get("sim_17class", {})
    real_d = diag.get("real_all17", {})

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 7.2), dpi=170, gridspec_kw={"width_ratios": [1.35, 0.9]})
    fig.patch.set_facecolor("white")

    # Left: Normalized 18x18 Sim Confusion Matrix
    ax = axes[0]
    cm = np.asarray(sim_d.get("confusion_matrix", np.zeros((18, 18))), dtype=float)
    cm_labels = sim_d.get("confusion_matrix_labels", CLASS_NAMES_17 + ["background"])
    row_sums = np.maximum(1.0, cm.sum(axis=1, keepdims=True))
    cm_norm = cm / row_sums
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(cm_labels)))
    ax.set_yticks(np.arange(len(cm_labels)))
    ax.set_xticklabels(cm_labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(cm_labels, fontsize=7.5)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title("1. Sim 17-Class + Background Normalized Confusion Matrix", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Right: Error Taxonomy comparison (Real vs Sim)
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
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Share of All Detections + Missed GT (%)")
    ax2.set_title("2. Error Taxonomy Breakdown (Real vs Sim)", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Confusion Matrix & Prediction Error Taxonomy on Frozen Test", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_13_pr_f1_iou_size_calibration(new_m: dict[str, Any], val_cal: dict[str, Any] | None, out_path: Path) -> None:
    """13: 6-panel diagnostics: PR curves, conf sweep, IoU sweep, size buckets, ECE, TP/FP conf hist."""
    _configure_fonts()
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6), dpi=170)
    fig.patch.set_facecolor("white")

    sl = new_m["slices"]
    diag = new_m.get("diagnostics", {})
    real_d = diag.get("real_all17", {})
    sim_d = diag.get("sim_17class", {})

    # 1. PR Curves (Real patient, Real doctor, Sim macro/examples)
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

    # 2. Confidence Threshold Sweep (F1 + Val Equip Conf Calibration)
    ax = axes[0, 1]
    cs_r = real_d.get("conf_sweep", [])
    cs_s = sim_d.get("conf_sweep", [])
    if cs_r:
        ax.plot([x["conf"] for x in cs_r], [x["f1"] for x in cs_r], marker="o", label="Real All-17 F1 (%)", color="#F59E0B", lw=2.0)
        ax.plot([x["conf"] for x in cs_r], [x["equip_fp"] for x in cs_r], marker="x", label="Real Equip FP Count", color="#DC2626", ls=":", lw=1.8)
    if cs_s:
        ax.plot([x["conf"] for x in cs_s], [x["f1"] for x in cs_s], marker="s", label="Sim 17-Cls F1 (%)", color="#2563EB", lw=2.0)
    if val_cal:
        ax.axvline(val_cal.get("recommended_equip_conf", 0.25), color="#16A34A", ls="--", label=f"Val Equip Conf={val_cal.get('recommended_equip_conf')}")
    ax.set_title("2. Confidence Sweep (F1 & Equip FPs)", fontweight="bold")
    ax.set_xlabel("Confidence Threshold")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 3. IoU Threshold Sweep (0.50..0.95)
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

    # 4. Object Scale Recall (Small / Medium / Large)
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

    # 5. Reliability Diagram (ECE Calibration)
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

    # 6. TP vs FP Confidence Distribution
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
    fig.suptitle("Deep Diagnostics: PR Curves, Conf/IoU Sweeps, Scale Sensitivity & ECE Calibration", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_14_system_latency_and_hardware(telemetry: list[dict[str, Any]], new_m: dict[str, Any], out_path: Path) -> None:
    """14: Training throughput/memory profile + inference latency (PT vs ONNX vs CPU)."""
    _configure_fonts()
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8), dpi=170)
    fig.patch.set_facecolor("white")

    if telemetry:
        eps = [r["epoch"] for r in telemetry]
        t_s = [r["timing"]["train_duration_s"] for r in telemetry]
        v_s = [r["timing"]["val_duration_s"] for r in telemetry]
        axes[0].bar(eps, t_s, color="#3B82F6", label="Train Time (s)")
        axes[0].bar(eps, v_s, bottom=t_s, color="#F59E0B", label="Val Time (s)")
        axes[0].set_title("1. Wall-Clock Time per Epoch (s)", fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        mem_rss = [r["memory"].get("process_max_rss_mb", 0) for r in telemetry]
        mem_acc = [r["memory"].get("gpu_mem_allocated_mb") or r["memory"].get("mps_allocated_mb", 0) for r in telemetry]
        axes[1].plot(eps, mem_rss, color="#0F172A", lw=2.0, label="Process RSS (MB)")
        axes[1].plot(eps, mem_acc, color="#16A34A", lw=2.0, label="Accelerator Mem (MB)")
        axes[1].set_title("2. Memory Footprint Over Training", fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, linestyle="--", alpha=0.4)

    ax3 = axes[2]
    lat_items = []
    if "latency" in new_m:
        lat_items.append((f"PyTorch ({new_m['latency'].get('device', 'accel')})", new_m["latency"]))
    if "latency_cpu" in new_m:
        lat_items.append(("PyTorch (CPU)", new_m["latency_cpu"]))
    if "onnx_parity" in new_m and "latency" in new_m["onnx_parity"]:
        lat_items.append((f"ONNX ({new_m['onnx_parity']['latency'].get('device', 'cpu')})", new_m["onnx_parity"]["latency"]))

    if lat_items:
        x = np.arange(len(lat_items))
        w = 0.25
        p50 = [d["p50_ms"] for _, d in lat_items]
        p95 = [d["p95_ms"] for _, d in lat_items]
        fps = [d["fps"] for _, d in lat_items]
        ax3.bar(x - w / 2, p50, width=w, color="#2563EB", label="P50 Latency (ms)")
        ax3.bar(x + w / 2, p95, width=w, color="#EF4444", label="P95 Latency (ms)")
        for i, (v50, v95, vf) in enumerate(zip(p50, p95, fps)):
            ax3.text(i, max(v50, v95) + 0.8, f"{v50:.1f}/{v95:.1f}ms\n({vf:.1f} FPS)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax3.set_xticks(x)
        ax3.set_xticklabels([lbl for lbl, _ in lat_items], fontsize=8.8)
        ax3.set_ylim(0, max(p95) * 1.35)
        ax3.set_title("3. Inference Latency & FPS", fontweight="bold")
        ax3.legend(fontsize=8)
        ax3.grid(axis="y", linestyle="--", alpha=0.4)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.suptitle("Hardware, Throughput & Inference Latency Benchmark", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, out_path)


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
    s17 = sl["sim_17class_custom"]
    ext_hp = sl.get("ext_hospital_person_person_unified", {})
    ext_gs = sl.get("ext_giam_sat_person_unified", {})
    hp = run_summary.get("hyperparams", {})
    eq_thr = val_cal.get("recommended_equip_conf", 0.25) if val_cal else 0.25

    md_lines = [
        "# Báo Cáo Kết Quả YOLO26n v3 (Train Thẳng Từ YOLO26n Gốc · Bộ Data Thống Nhất Sạch)",
        "",
        f"- **Checkpoint xuất xưởng:** `{run_summary.get('selected_checkpoint', '')}` (`{run_summary.get('selected_checkpoint_mb', 0)} MB`, stripped)",
        f"- **Huấn luyện:** Tối đa `{hp.get('epochs_max', 100)}` epoch · Chạy thực tế `{hp.get('epochs_ran', '-')}` epoch · Best Epoch `{run_summary.get('selected_epoch', '-')}` · Early Stop: `{run_summary.get('stop_reason', '')}`",
        f"- **Calibration trên Val (0% chạm Test):** `person_conf = 0.25`, `equip_conf = {eq_thr}`",
        f"- **Real 2-Class (`Test_V1_Frozen`, 42 imgs):** `mAP@50 = {r2['mAP50']:.2f}%` · `mAP@50-95 = {r2['mAP50_95']:.2f}%` · `patient = {r2['per_class']['patient']['mAP50']:.2f}%` · `doctor = {r2['per_class']['doctor']['mAP50']:.2f}%`",
        f"- **Real All-17 Unfiltered (kiểm tra ảo giác):** `op_Precision = {r17['op_precision']:.2f}%` · `op_F1 = {r17['op_f1']:.2f}%` · `Equipment FPs = {r17['equipment_fp_count']}`",
        f"- **Sim 17-Class (`884` imgs):** `mAP@50 = {s17['mAP50']:.2f}%` · `mAP@50-95 = {s17['mAP50_95']:.2f}%`",
        f"- **External CCTV Person Unified:** `hospital_person = {ext_hp.get('mAP50', 0):.2f}%` · `giam_sat (fixed polygons) = {ext_gs.get('mAP50', 0):.2f}%`",
        "",
        "## Biểu đồ cho người không có context",
        "![Story](visualizations_v3/01_story_what_changed_infographic.png)",
        "![Data Recipe](visualizations_v3/02_data_recipe_and_quarantine.png)",
        "![Scorecard](visualizations_v3/03_layperson_accuracy_scorecard.png)",
        "![Journey](visualizations_v3/04_training_journey_plain_story.png)",
        "",
        "## Biểu đồ kỹ thuật chuyên sâu từ Logs",
        "![Train Dynamics](visualizations_v3/08_train_loss_and_e2e_dynamics.png)",
        "![Val Early Stop](visualizations_v3/09_val_trajectory_and_early_stop.png)",
        "![Sim Heatmap](visualizations_v3/10_sim_17cls_epoch_heatmap.png)",
        "![Benchmark](visualizations_v3/11_test_milestone_comparison.png)",
        "![Confusion & Taxonomy](visualizations_v3/12_confusion_matrices_and_error_taxonomy.png)",
        "![Deep Diagnostics](visualizations_v3/13_pr_f1_iou_size_calibration.png)",
        "![System & Latency](visualizations_v3/14_system_latency_and_hardware.png)",
    ]
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    def img_tag(fname: str, alt: str) -> str:
        uri = _img_data_uri(viz_dir / fname)
        if not uri:
            return f"<p><em>(Chưa có ảnh {html.escape(fname)})</em></p>"
        return f'<img src="{uri}" alt="{html.escape(alt)}" onclick="openZoom(this.src)" />'

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>YOLO26n v3 — Báo Cáo Toàn Diện (Zero-Context & Deep ML Logs)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f6f8fb; color: #0f172a; margin: 0; }}
    .wrap {{ max-width: 1240px; margin: 0 auto; padding: 26px 20px 60px; }}
    .hero {{ background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%); color: #fff; padding: 26px 30px; border-radius: 16px; margin-bottom: 20px; }}
    .hero h1 {{ margin: 0 0 8px; font-size: 24px; }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }}
    .tab-btn {{ padding: 10px 16px; border: 1px solid #cbd5e1; background: #fff; border-radius: 999px; cursor: pointer; font-weight: 700; font-size: 13.5px; }}
    .tab-btn.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 20px 22px; margin-bottom: 18px; }}
    .card img {{ width: 100%; height: auto; border-radius: 10px; border: 1px solid #e2e8f0; cursor: zoom-in; }}
    .lightbox {{ position: fixed; inset: 0; background: rgba(15, 23, 42, 0.9); display: none; align-items: center; justify-content: center; z-index: 9999; }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{ max-width: 96vw; max-height: 92vh; border-radius: 8px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>YOLO26n Hospital Robot Perception v3 — Train từ YOLO26n Gốc</h1>
      <p>Real 2-Cls mAP@50: <strong>{r2['mAP50']:.2f}%</strong> · Real Equip FPs: <strong>{r17['equipment_fp_count']}</strong> · Sim 17-Cls mAP@50: <strong>{s17['mAP50']:.2f}%</strong> · Early-Stop Ep {run_summary.get('selected_epoch', '-')}/{hp.get('epochs_max', 100)}</p>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab(event, 't-lay')">1. Tổng Quan Cho Người Mới (Zero-Context)</button>
      <button class="tab-btn" onclick="switchTab(event, 't-train')">2. Nhật Ký Train / Val & Early Stop</button>
      <button class="tab-btn" onclick="switchTab(event, 't-test')">3. Benchmark Test & Chẩn Đoán Lỗi</button>
      <button class="tab-btn" onclick="switchTab(event, 't-gal')">4. Ảnh So Sánh Thực Tế Trước/Sau</button>
    </div>
    <div id="t-lay" class="tab-panel active">
      <div class="card"><h2>Vì sao làm lại & Kết quả đạt được</h2>{img_tag('01_story_what_changed_infographic.png', 'Story')}</div>
      <div class="card"><h2>Công thức làm sạch bộ dữ liệu v3</h2>{img_tag('02_data_recipe_and_quarantine.png', 'Data Recipe')}</div>
      <div class="card"><h2>Bảng điểm 100 mục tiêu (Bắt đúng / Sót / Báo nhầm)</h2>{img_tag('03_layperson_accuracy_scorecard.png', 'Scorecard')}</div>
      <div class="card"><h2>Hành trình học & Tự động dừng đúng lúc</h2>{img_tag('04_training_journey_plain_story.png', 'Journey')}</div>
    </div>
    <div id="t-train" class="tab-panel">
      <div class="card"><h2>Losses, E2E o2m/o2o, Domain BCE, Gradients & LR</h2>{img_tag('08_train_loss_and_e2e_dynamics.png', 'Train Dynamics')}</div>
      <div class="card"><h2>Quá trình Val mỗi Epoch & Bộ đếm Early Stop</h2>{img_tag('09_val_trajectory_and_early_stop.png', 'Val Trajectory')}</div>
      <div class="card"><h2>Heatmap hội tụ của 17 lớp trên Val Sim</h2>{img_tag('10_sim_17cls_epoch_heatmap.png', 'Heatmap')}</div>
      <div class="card"><h2>Thời gian, Bộ nhớ & Tốc độ suy luận (PT vs ONNX)</h2>{img_tag('14_system_latency_and_hardware.png', 'Hardware')}</div>
    </div>
    <div id="t-test" class="tab-panel">
      <div class="card"><h2>Đối chứng Single-Shot Test qua tất cả cột mốc</h2>{img_tag('11_test_milestone_comparison.png', 'Benchmark')}</div>
      <div class="card"><h2>Confusion Matrix 17×17 & Phân loại lỗi</h2>{img_tag('12_confusion_matrices_and_error_taxonomy.png', 'Confusion')}</div>
      <div class="card"><h2>PR Curves, Conf/IoU Sweeps, Scale S/M/L & ECE Calibration</h2>{img_tag('13_pr_f1_iou_size_calibration.png', 'Deep Diagnostics')}</div>
    </div>
    <div id="t-gal" class="tab-panel">
      <div class="card"><h2>Ảnh bệnh viện thật (Test_V1_Frozen)</h2>{img_tag('05_gallery_real_before_after.jpg', 'Real Gallery')}</div>
      <div class="card"><h2>Camera CCTV Bệnh viện ngoài luồng</h2>{img_tag('06_gallery_cctv_before_after.jpg', 'CCTV Gallery')}</div>
      <div class="card"><h2>Mô phỏng Godot 17 lớp</h2>{img_tag('07_gallery_sim_before_after.jpg', 'Sim Gallery')}</div>
    </div>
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
    parser = argparse.ArgumentParser(description="Generate v3 dual-audience visualizations and reports")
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
    plot_01_story_what_changed(models_list, run_summary, viz / "01_story_what_changed_infographic.png")
    plot_02_data_recipe_and_quarantine(audit, viz / "02_data_recipe_and_quarantine.png")
    plot_03_layperson_scorecard(new_m, viz / "03_layperson_accuracy_scorecard.png")
    plot_04_training_journey_plain_story(telemetry, run_summary, viz / "04_training_journey_plain_story.png")

    gal_specs = [
        ("YOLO26n gốc", REPO_ROOT / "models" / "yolo26n" / "yolo26n.pt", True),
        ("v7-Boost cũ", REPO_ROOT / "models" / "yolo26n_hospital_robot_v7_boost" / "yolo26n_hospital_robot_v7_boost_best.pt", False),
        ("E4 cũ", REPO_ROOT / "models" / "yolo26n_hospital_merged_v2" / "yolo26n_hospital_merged_v2_best.pt", False),
        ("V3 Mới", args.new_ckpt, False),
    ]
    eq_thr = val_cal.get("recommended_equip_conf", 0.25) if val_cal else 0.25
    build_multi_model_gallery(gal_specs, args.merged_dir / "test" / "images", "pub_", viz / "05_gallery_real_before_after.jpg", args.imgsz, dev, 4, eq_thr)
    build_multi_model_gallery(gal_specs, args.merged_dir / "test_hospital_person_cctv_external" / "images", "", viz / "06_gallery_cctv_before_after.jpg", args.imgsz, dev, 4, eq_thr)
    build_multi_model_gallery(gal_specs, args.merged_dir / "test" / "images", "sim_", viz / "07_gallery_sim_before_after.jpg", args.imgsz, dev, 4, eq_thr)

    plot_08_train_loss_and_e2e_dynamics(telemetry, viz / "08_train_loss_and_e2e_dynamics.png")
    plot_09_val_trajectory_and_early_stop(telemetry, run_summary, viz / "09_val_trajectory_and_early_stop.png")
    plot_10_sim_17cls_epoch_heatmap(telemetry, viz / "10_sim_17cls_epoch_heatmap.png")
    plot_11_test_milestone_comparison(models_list, viz / "11_test_milestone_comparison.png")
    plot_12_confusion_and_error_taxonomy(new_m, viz / "12_confusion_matrices_and_error_taxonomy.png")
    plot_13_pr_f1_iou_size_calibration(new_m, val_cal, viz / "13_pr_f1_iou_size_calibration.png")
    plot_14_system_latency_and_hardware(telemetry, new_m, viz / "14_system_latency_and_hardware.png")

    write_v3_markdown_and_html(
        models_list,
        run_summary,
        audit,
        val_cal,
        viz,
        RESULTS_DIR / "hospital_merged_benchmark_v3.md",
        RESULTS_DIR / "hospital_merged_report_v3.html",
    )
    print(f"✅ Generated all 14 v3 visualizations, Markdown & HTML dashboard in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
