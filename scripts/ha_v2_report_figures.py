"""Regenerate the two ha_v2 benchmark figures for Chapter 5 with improved accessibility,
consistent Vietnamese formatting, shared [0, 1] heatmap scale, and 2x3 diagnosis layout.

Reads:
  - docs/AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/metrics.json
  - docs/AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/artifacts/ha_v2_yolo26_ft_vs_pre_diagnosis.png
    (read-only source for the 6 cropped d=1 m photos because raw ha_3a images are not in git)
Writes:
  - latex/figures/vision/ha_v2_sim2real_heatmaps.png
  - latex/figures/vision/ha_v2_yolo26_ft_vs_pre_diagnosis.png
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HA_DIR = ROOT / "docs/AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2"
METRICS_PATH = HA_DIR / "metrics.json"
ORIG_DIAG_PATH = HA_DIR / "artifacts/ha_v2_yolo26_ft_vs_pre_diagnosis.png"
FIG = ROOT / "latex/figures/vision"
FIG.mkdir(parents=True, exist_ok=True)

TEXT, MUTED = "#191919", "#555555"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "font.size": 9.5,
    "axes.edgecolor": "#444444",
    "axes.labelcolor": TEXT,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

DISTS = [1, 2, 3, 4, 5]
ANGLES_6 = [0, 45, -45, 90, -90, 180]
ANGLE_LABELS_6 = ["0°", "+45°", "−45°", "+90°", "−90°", "180°"]
ANGLES_3 = [0, 45, -45]
ANGLE_LABELS_3 = ["0°", "+45°", "−45°"]

# 28 oracle-fallback OSNet cells (*) are transcribed from the original artifact
# docs/AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/artifacts/ha_v2_sim2real_heatmaps.png
# because per_frame_results.csv is not committed in the repo. Cross-checked against
# metrics.json by_angle_1to5m[*].paired_body_oracle_cos (mean delta <= 0.002 on non-FT angles)
# and headline.osnet_oracle_paired_cos_mean (0.7307 vs 0.7293 with 2 FT cells substituted).
OSNET_MATRIX_ORIG = np.array([
    [0.78, 0.75, 0.74, 0.67, 0.71, 0.76],
    [0.79, 0.76, 0.79, 0.78, 0.71, 0.74],
    [0.69, 0.80, 0.77, 0.79, 0.69, 0.72],
    [0.58, 0.78, 0.73, 0.73, 0.73, 0.73],
    [0.65, 0.75, 0.67, 0.72, 0.75, 0.62],
])
# The 2 frames where YOLO26n v6 actually detected the person (index 30 and 38 absent from missed list):
# Panel 1 cell mean conf values from original artifact (0.22 at 3m/+45° and 0.27 at 4m/0°).
FT_DETECTED_CELL_MEAN = {(3, 45): 0.22, (4, 0): 0.27}


def vn_num(v: float, decimals: int = 2) -> str:
    return f"{v:.{decimals}f}".replace(".", ",")


def _rel_luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = rgb[:3]
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
    l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def best_text_color(bg_rgba: tuple[float, float, float, float]) -> tuple[str, float]:
    white = (1.0, 1.0, 1.0)
    dark = (0.0, 0.0, 0.0)  # pure black guarantees WCAG AA >= 4.58:1 against every RGB color
    cw = contrast_ratio(bg_rgba[:3], white)
    cd = contrast_ratio(bg_rgba[:3], dark)
    return ("#ffffff", cw) if cw >= cd else ("#000000", cd)


def fig_heatmaps(metrics: dict) -> None:
    missed = metrics["error_analysis"]["yolo_real_missed_frames"]
    pre_cells: dict[tuple[int, int], list[float]] = defaultdict(list)
    for row in missed:
        pre_cells[(int(row["distance_m"]), int(row["view_deg"]))].append(float(row["coco_conf"]))
    pre_min = min(float(r["coco_conf"]) for r in missed)
    pre_max = max(float(r["coco_conf"]) for r in missed)

    # Panel 1: YOLO26n FT cell mean conf + Pre conf in parentheses (from 58 missed frames)
    p1 = np.zeros((len(DISTS), len(ANGLES_6)), dtype=float)
    p1_pre = np.zeros_like(p1)
    for r, d in enumerate(DISTS):
        for c, a in enumerate(ANGLES_6):
            p1[r, c] = FT_DETECTED_CELL_MEAN.get((d, a), 0.0)
            vals = pre_cells[(d, a)]
            p1_pre[r, c] = sum(vals) / len(vals)

    # Panel 2: SFace paired cos (only 3 frontal angles have faces visible)
    sface_lookup = {
        (int(x["distance_m"]), int(x["view_deg"])): x["paired_cos"]
        for x in metrics["sface_cells_1to5m"]
    }
    p2 = np.full((len(DISTS), len(ANGLES_3)), np.nan, dtype=float)
    for r, d in enumerate(DISTS):
        for c, a in enumerate(ANGLES_3):
            v = sface_lookup.get((d, a))
            if v is not None:
                p2[r, c] = float(v)

    # Panel 3: OSNet paired cos (replace the 2 non-star FT cells directly from metrics.json)
    p3 = OSNET_MATRIX_ORIG.copy()
    by_d = {int(x["distance_m"]): x for x in metrics["by_distance"]}
    p3[2, 1] = float(by_d[3]["paired_body_cos"])  # 3 m, +45° -> 0.803
    p3[3, 0] = float(by_d[4]["paired_body_cos"])  # 4 m, 0°   -> 0.584
    oracle_mean = float(metrics["headline"]["osnet_oracle_paired_cos_mean"])

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#f0f0f0")
    norm = Normalize(vmin=0.0, vmax=1.0)

    fig = plt.figure(figsize=(10.8, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[6.0, 3.1, 6.0, 0.28], wspace=0.14)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
    cax = fig.add_subplot(gs[0, 3])

    min_wcag = 999.0

    # --- Panel 1 ---
    ax = axes[0]
    ax.imshow(p1, cmap=cmap, norm=norm, aspect="auto")
    for r in range(len(DISTS)):
        for c in range(len(ANGLES_6)):
            fg, cr = best_text_color(cmap(norm(p1[r, c])))
            min_wcag = min(min_wcag, cr)
            txt = f"{vn_num(p1[r, c], 2)}\n({vn_num(p1_pre[r, c], 2)})"
            ax.text(c, r, txt, ha="center", va="center", fontsize=7.2, color=fg,
                    fontweight="bold" if p1[r, c] > 0 else "normal", linespacing=1.18)
    ax.set_xticks(range(len(ANGLES_6)), ANGLE_LABELS_6, fontsize=8.0)
    ax.set_yticks(range(len(DISTS)), [f"{d} m" for d in DISTS], fontsize=8.6)
    ax.set_title(
        f"1. YOLO26n fine-tune (conf ảnh thật)\n(ngoặc: YOLO26n COCO, 58/60 lỗi: {vn_num(pre_min, 2)}–{vn_num(pre_max, 2)})",
        fontsize=8.2, pad=8, color=TEXT,
    )

    # --- Panel 2 ---
    ax = axes[1]
    masked_p2 = np.ma.masked_invalid(p2)
    ax.imshow(masked_p2, cmap=cmap, norm=norm, aspect="auto")
    for r in range(len(DISTS)):
        for c in range(len(ANGLES_3)):
            if np.isnan(p2[r, c]):
                ax.text(c, r, "bỏ sót", ha="center", va="center", fontsize=7.2, color="#4d4d4d")
            else:
                fg, cr = best_text_color(cmap(norm(p2[r, c])))
                min_wcag = min(min_wcag, cr)
                ax.text(c, r, vn_num(p2[r, c], 3), ha="center", va="center", fontsize=8.3,
                        color=fg, fontweight="bold")
    ax.set_xticks(range(len(ANGLES_3)), ANGLE_LABELS_3, fontsize=8.0)
    ax.set_yticks(range(len(DISTS)), [])
    ax.tick_params(axis="y", left=False)
    ax.set_title(
        "2. SFace cos theo cặp (Sim↔Real)\n(ngưỡng 0,363; chỉ 3 góc thấy mặt)",
        fontsize=8.2, pad=8, color=TEXT,
    )

    # --- Panel 3 ---
    ax = axes[2]
    ax.imshow(p3, cmap=cmap, norm=norm, aspect="auto")
    for r, d in enumerate(DISTS):
        for c, a in enumerate(ANGLES_6):
            fg, cr = best_text_color(cmap(norm(p3[r, c])))
            min_wcag = min(min_wcag, cr)
            is_ft = (d, a) in FT_DETECTED_CELL_MEAN
            star = "" if is_ft else "*"
            ax.text(c, r, f"{vn_num(p3[r, c], 2)}{star}", ha="center", va="center",
                    fontsize=7.5, color=fg, fontweight="bold" if is_ft else "normal")
    ax.set_xticks(range(len(ANGLES_6)), ANGLE_LABELS_6, fontsize=8.0)
    ax.set_yticks(range(len(DISTS)), [])
    ax.tick_params(axis="y", left=False)
    ax.set_title(
        f"3. OSNet cos toàn thân (Sim↔Real)\n(* = oracle do v6 bỏ sót; TB: {vn_num(oracle_mean, 3)})",
        fontsize=8.2, pad=8, color=TEXT,
    )

    # Subtle cell gridlines for all panels
    for ax in axes:
        n_rows, n_cols = (len(DISTS), len(ANGLES_3)) if ax is axes[1] else (len(DISTS), len(ANGLES_6))
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#555555")
            ax.spines[sp].set_linewidth(0.75)

    # Single shared [0, 1] colorbar
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn_num(v, 1)))
    cb.ax.tick_params(labelsize=8.0)
    cb.set_label("Thang chung [0,0 – 1,0]: conf / cosine", fontsize=8.3, labelpad=6)

    fig.suptitle(
        "Digital Twin ha_v2 — Bản đồ nhiệt Sim↔Real (11 nhân vật, lưới căn chỉnh 5 khoảng cách × 6 góc)",
        fontsize=10.8, fontweight="bold", y=1.03, color=TEXT,
    )
    fig.text(
        0.5, -0.055,
        "28 ô (*) ở Panel 3 trích từ ảnh gốc (do thiếu per_frame_results.csv); 3 m/+45° (0,80) và 4 m/0° (0,58) từ metrics.json. "
        "Panel 1: hai ô 0,22 và 0,27 là TB 2 khung; số trong ngoặc là từ 1 khung lỗi còn lại.",
        ha="center", va="top", fontsize=7.6, color=MUTED,
    )
    fig.savefig(FIG / "ha_v2_sim2real_heatmaps.png")
    plt.close(fig)
    print(f"ok ha_v2_sim2real_heatmaps.png (min cell WCAG contrast = {min_wcag:.2f}:1)")


def fig_diagnosis(metrics: dict) -> None:
    src = np.array(Image.open(ORIG_DIAG_PATH).convert("RGB"))
    # Verified layout of original artifact: 6 horizontal strips of width 260 px, dark label bar y=0..56, photo y=57..345.
    photo_y0 = 57
    strip_w = 260
    assert src.shape[1] == 6 * strip_w, f"Unexpected source width: {src.shape}"

    missed_lookup = {
        r["file"]: float(r["coco_conf"])
        for r in metrics["error_analysis"]["yolo_real_missed_frames"]
    }
    # Column-major mapping: columns = 0°, +180°, +45°; rows = r1, r2
    tiles = [
        # (row, col, orig_strip_idx, filename, angle_label, rep_label)
        (0, 0, 0, "ha_d1.0_v+0_r1.png", "v = 0°", "r1"),
        (1, 0, 1, "ha_d1.0_v+0_r2.png", "v = 0°", "r2"),
        (0, 1, 2, "ha_d1.0_v+180_r1.png", "v = +180°", "r1"),
        (1, 1, 3, "ha_d1.0_v+180_r2.png", "v = +180°", "r2"),
        (0, 2, 4, "ha_d1.0_v+45_r1.png", "v = +45°", "r1"),
        (1, 2, 5, "ha_d1.0_v+45_r2.png", "v = +45°", "r2"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(8.8, 6.75))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.865, bottom=0.11, wspace=0.08, hspace=0.20)

    for row, col, idx, fname, ang_lab, rep_lab in tiles:
        ax = axes[row, col]
        crop = src[photo_y0:, idx * strip_w:(idx + 1) * strip_w]
        ax.imshow(crop)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#333333")
            ax.spines[sp].set_linewidth(0.8)
        conf = missed_lookup[fname]
        ax.set_title(
            f"{ang_lab} · {rep_lab}  (Pre conf = {vn_num(conf, 3)})",
            fontsize=8.6, fontweight="bold", color=TEXT, pad=5,
        )
        # Clear red status badge anchored at bottom-inside of photo frame (no overlap with green box borders)
        ax.text(
            0.5, 0.04, "YOLO26n v6: KHÔNG PHÁT HIỆN",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color="#ffffff",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#c62828", edgecolor="white", linewidth=0.8, alpha=0.92),
        )

    fig.suptitle(
        "Chẩn đoán YOLO26n bỏ sót trên ảnh thật ha_3a ở cự ly d = 1 m (3 góc × 2 khung r1, r2)",
        fontsize=10.8, fontweight="bold", y=0.955, color=TEXT,
    )
    leg_handles = [
        Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="#00e600", linewidth=2.2,
                  label="Khung xanh lá: YOLO26n COCO pretrained (phát hiện 60/60 ảnh)"),
        Patch(facecolor="#c62828", edgecolor="white",
              label="Nhãn đỏ: YOLO26n fine-tune v6 không tạo khung (bỏ sót 58/60 ảnh)"),
    ]
    fig.legend(
        handles=leg_handles, loc="lower center", ncol=2, frameon=True,
        facecolor="#fafafa", edgecolor="#cccccc", fontsize=8.0,
        bbox_to_anchor=(0.5, 0.032), columnspacing=1.8, borderpad=0.45,
    )
    fig.text(
        0.5, 0.004,
        "Ghi chú: ảnh gốc ha_3a không lưu trong repo; 6 khung (260×289 px) được trích từ artifact gốc (57 px đỉnh đã bị dải nhãn cũ che).",
        ha="center", va="bottom", fontsize=7.0, color=MUTED,
    )
    fig.savefig(FIG / "ha_v2_yolo26_ft_vs_pre_diagnosis.png")
    plt.close(fig)
    print("ok ha_v2_yolo26_ft_vs_pre_diagnosis.png")


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text())
    fig_heatmaps(metrics)
    fig_diagnosis(metrics)


if __name__ == "__main__":
    main()
