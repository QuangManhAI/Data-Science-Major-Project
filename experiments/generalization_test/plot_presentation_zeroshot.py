"""Generate a widescreen presentation-ready Zero-Shot generalization figure.

Top row: Two screenshot placeholders (or embedded captures via --img-2d / --img-3d)
         comparing the 2D Python Simulator vs 3D Godot Training Simulator views.
Bottom row: Two plain-language comparison panels (no T0/T4 jargon):
  (a) Patients Helped per Shift & Zero-Shot Retention
  (b) Navigation Deadlocks (Stagnation Timeouts per Shift)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "figures" / "fig1_presentation_zeroshot.png"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 14.5,
    "figure.titleweight": "bold",
})

C_2D = "#3B82F6"      # Clean Blue: 2D Python Pre-trained
C_3D = "#EA580C"      # Warm Orange: 3D Godot Fine-tuned
C_TARGET = "#059669"  # Emerald: H1 Target
C_DARK = "#1F2937"
C_MUTED = "#6B7280"


def _clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _add_jitter_dots(ax, x_center, values, seed=42, width=0.07):
    rng = np.random.default_rng(seed)
    xs = x_center + rng.uniform(-width, width, size=len(values))
    ax.scatter(
        xs, values, color=C_DARK, edgecolor="white", linewidth=0.75,
        s=36, zorder=5, alpha=0.9,
    )


def _draw_view_panel(
    ax,
    title: str,
    placeholder_title: str,
    caption: str,
    accent: str,
    bg_tint: str,
    img_path: str | None,
):
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(title, pad=8, color=C_DARK)

    if img_path:
        p = Path(img_path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        img = mpimg.imread(str(p))
        ax.imshow(img, extent=(0.2, 15.8, 0.8, 8.8), aspect="auto", zorder=1)
        frame = patches.FancyBboxPatch(
            (0.2, 0.8), 15.6, 8.0,
            boxstyle="round,pad=0.05,rounding_size=0.35",
            linewidth=2.0, edgecolor=accent, facecolor="none", zorder=3,
        )
        ax.add_patch(frame)
    else:
        box = patches.FancyBboxPatch(
            (0.25, 0.85), 15.5, 7.85,
            boxstyle="round,pad=0.05,rounding_size=0.4",
            linewidth=2.0, linestyle="--", edgecolor=accent, facecolor=bg_tint, zorder=1,
        )
        ax.add_patch(box)
        ax.text(
            8.0, 5.25, placeholder_title,
            ha="center", va="center", fontsize=12.0, fontweight="bold", color=accent,
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": accent, "lw": 1.2, "alpha": 0.95},
            zorder=3,
        )
        ax.text(
            8.0, 2.75, "16:9 Training Frame Placeholder",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_MUTED, zorder=3,
        )

    ax.text(8.0, 0.2, caption, ha="center", va="center", fontsize=9.2, color=C_DARK, style="italic")


def build_figure(zs: dict, out_path: Path, img_2d: str | None = None, img_3d: str | None = None):
    runs = zs["runs"]
    env_labels = [
        "Training Hospital\n(Seen Layout & Visuals)",
        "Unseen Test Hospital\n(New Layout, Clutter & Lighting)",
    ]
    x = np.arange(len(env_labels))
    w = 0.34

    fig = plt.figure(figsize=(14.0, 9.2), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.88, 1.15], hspace=0.30, wspace=0.22)
    fig.suptitle(
        "Zero-Shot Generalization: 2D Python Pre-trained vs 3D Godot Fine-tuned Policy (n = 6 Shifts Each)",
        y=0.975,
    )

    # Top-Left: 2D Python View Placeholder
    ax_top_l = fig.add_subplot(gs[0, 0])
    _draw_view_panel(
        ax_top_l,
        title="Training Scenario A: 2D Python Simulator",
        placeholder_title="[ Insert 2D Python Sim View Here ]",
        caption="Fast 2D floorplan & kinematics (no 3D textures or lighting)",
        accent=C_2D,
        bg_tint="#EFF6FF",
        img_path=img_2d,
    )

    # Top-Right: 3D Godot View Placeholder
    ax_top_r = fig.add_subplot(gs[0, 1])
    _draw_view_panel(
        ax_top_r,
        title="Training Scenario B: 3D Godot Simulator",
        placeholder_title="[ Insert 3D Godot Training Capture Here ]",
        caption="3D RGB camera + YOLO, Face/ReID & Voice pipeline on Training Hospital",
        accent=C_3D,
        bg_tint="#FFF7ED",
        img_path=img_3d,
    )

    # Bottom-Left: (a) Patients Helped per Shift & Zero-Shot Retention
    ax_a = fig.add_subplot(gs[1, 0])
    _clean_spines(ax_a)
    m_2d = [runs["T0_round11c"]["metrics"]["helped"]["mean"], runs["T4_round11c"]["metrics"]["helped"]["mean"]]
    sd_2d = [runs["T0_round11c"]["metrics"]["helped"]["std"], runs["T4_round11c"]["metrics"]["helped"]["std"]]
    v_2d = [runs["T0_round11c"]["metrics"]["helped"]["values"], runs["T4_round11c"]["metrics"]["helped"]["values"]]

    m_3d = [runs["T0_best"]["metrics"]["helped"]["mean"], runs["T4_best"]["metrics"]["helped"]["mean"]]
    sd_3d = [runs["T0_best"]["metrics"]["helped"]["std"], runs["T4_best"]["metrics"]["helped"]["std"]]
    v_3d = [runs["T0_best"]["metrics"]["helped"]["values"], runs["T4_best"]["metrics"]["helped"]["values"]]

    ret_2d = round(100.0 * m_2d[1] / m_2d[0])
    ret_3d = round(100.0 * m_3d[1] / m_3d[0])

    ax_a.axhline(1.8, color=C_TARGET, linestyle="--", linewidth=1.6, label="Target (≥ 1.80 / shift)", zorder=1)
    ax_a.bar(
        x - w / 2, m_2d, yerr=sd_2d, capsize=5, width=w, color=C_2D, alpha=0.86,
        edgecolor=C_DARK, linewidth=0.9, error_kw={"elinewidth": 1.3, "ecolor": C_DARK},
        label="2D Python Pre-trained", zorder=2,
    )
    ax_a.bar(
        x + w / 2, m_3d, yerr=sd_3d, capsize=5, width=w, color=C_3D, alpha=0.86,
        edgecolor=C_DARK, linewidth=0.9, error_kw={"elinewidth": 1.3, "ecolor": C_DARK},
        label="3D Godot Fine-tuned", zorder=2,
    )

    badges_2d = [f"{m_2d[0]:.2f}\n(Seen Ref)", f"{m_2d[1]:.2f}\n({ret_2d}% retained)"]
    badges_3d = [f"{m_3d[0]:.2f}\n(Seen Ref)", f"{m_3d[1]:.2f}\n({ret_3d}% retained)"]
    for i in range(2):
        _add_jitter_dots(ax_a, x[i] - w / 2, v_2d[i], seed=10 + i)
        _add_jitter_dots(ax_a, x[i] + w / 2, v_3d[i], seed=20 + i)

        y_top_2d = max(max(v_2d[i]), m_2d[i] + sd_2d[i]) + 0.16
        y_top_3d = max(max(v_3d[i]), m_3d[i] + sd_3d[i]) + 0.16
        ax_a.text(
            x[i] - w / 2, min(y_top_2d, 4.35), badges_2d[i], ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color=C_DARK,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": C_2D, "lw": 1.0, "alpha": 0.94},
            zorder=6,
        )
        ax_a.text(
            x[i] + w / 2, min(y_top_3d, 4.35), badges_3d[i], ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color=C_DARK,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": C_3D, "lw": 1.0, "alpha": 0.94},
            zorder=6,
        )

    ax_a.set_xticks(x, env_labels)
    ax_a.set_ylabel("Patients Helped per 480 s Shift")
    ax_a.set_ylim(0, 5.35)
    ax_a.legend(loc="upper right", frameon=True)
    ax_a.set_title("(a) Patients Helped per Shift & Zero-Shot Retention")

    # Bottom-Right: (b) Navigation Deadlocks (Stagnation Timeouts / Shift)
    ax_b = fig.add_subplot(gs[1, 1])
    _clean_spines(ax_b)
    s_2d = [runs["T0_round11c"]["metrics"]["stagnation"]["mean"], runs["T4_round11c"]["metrics"]["stagnation"]["mean"]]
    ssd_2d = [runs["T0_round11c"]["metrics"]["stagnation"]["std"], runs["T4_round11c"]["metrics"]["stagnation"]["std"]]
    sv_2d = [runs["T0_round11c"]["metrics"]["stagnation"]["values"], runs["T4_round11c"]["metrics"]["stagnation"]["values"]]

    s_3d = [runs["T0_best"]["metrics"]["stagnation"]["mean"], runs["T4_best"]["metrics"]["stagnation"]["mean"]]
    ssd_3d = [runs["T0_best"]["metrics"]["stagnation"]["std"], runs["T4_best"]["metrics"]["stagnation"]["std"]]
    sv_3d = [runs["T0_best"]["metrics"]["stagnation"]["values"], runs["T4_best"]["metrics"]["stagnation"]["values"]]

    d_2d = s_2d[1] - s_2d[0]
    d_3d = s_3d[1] - s_3d[0]

    ax_b.axhline(1.5, color=C_TARGET, linestyle="--", linewidth=1.6, label="Target (≤ 1.50 / shift)", zorder=1)
    ax_b.bar(
        x - w / 2, s_2d, yerr=ssd_2d, capsize=5, width=w, color=C_2D, alpha=0.86,
        edgecolor=C_DARK, linewidth=0.9, error_kw={"elinewidth": 1.3, "ecolor": C_DARK},
        label="2D Python Pre-trained", zorder=2,
    )
    ax_b.bar(
        x + w / 2, s_3d, yerr=ssd_3d, capsize=5, width=w, color=C_3D, alpha=0.86,
        edgecolor=C_DARK, linewidth=0.9, error_kw={"elinewidth": 1.3, "ecolor": C_DARK},
        label="3D Godot Fine-tuned", zorder=2,
    )

    st_badges_2d = [f"{s_2d[0]:.2f}", f"{s_2d[1]:.2f}\n({d_2d:+.2f})"]
    st_badges_3d = [f"{s_3d[0]:.2f}", f"{s_3d[1]:.2f}\n({d_3d:+.2f})"]
    for i in range(2):
        _add_jitter_dots(ax_b, x[i] - w / 2, sv_2d[i], seed=30 + i)
        _add_jitter_dots(ax_b, x[i] + w / 2, sv_3d[i], seed=40 + i)

        y_top_2d = max(max(sv_2d[i]), s_2d[i] + ssd_2d[i]) + 0.30
        y_top_3d = max(max(sv_3d[i]), s_3d[i] + ssd_3d[i]) + 0.30
        ax_b.text(
            x[i] - w / 2, min(y_top_2d, 9.65), st_badges_2d[i], ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color=C_DARK,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": C_2D, "lw": 1.0, "alpha": 0.94},
            zorder=6,
        )
        ax_b.text(
            x[i] + w / 2, min(y_top_3d, 9.65), st_badges_3d[i], ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color=C_DARK,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": C_3D, "lw": 1.0, "alpha": 0.94},
            zorder=6,
        )

    ax_b.set_xticks(x, env_labels)
    ax_b.set_ylabel("Stagnation Timeouts per 480 s Shift (Lower = Better)")
    ax_b.set_ylim(0, 11.4)
    ax_b.legend(loc="upper left", frameon=True)
    ax_b.set_title("(b) Navigation Deadlocks on Unseen Obstacles & Corners")

    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Generated {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Generate presentation Zero-Shot figure.")
    parser.add_argument("--img-2d", type=str, default=None, help="Optional 2D Python simulator screenshot path")
    parser.add_argument("--img-3d", type=str, default=None, help="Optional 3D Godot training capture path")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="Output PNG path")
    args = parser.parse_args()

    zs = json.loads((BASE_DIR / "zeroshot_summary.json").read_text(encoding="utf-8"))
    build_figure(zs, Path(args.out), img_2d=args.img_2d, img_3d=args.img_3d)


if __name__ == "__main__":
    main()
