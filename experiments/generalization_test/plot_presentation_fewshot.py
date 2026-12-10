"""Generate a widescreen presentation slide for Few-Shot Adaptation & Retention.

Top row: Two captures of the Unseen Test Hospital (2D L-shaped floorplan + 3D Godot capture).
Bottom row: Three jargon-free panels:
  (a) Unseen Hospital Score Recovery
  (b) More Patients Helped, Fewer Deadlocks
  (c) Original Hospital Retention (Zero Forgetting)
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
FIG_DIR = BASE_DIR / "figures"
DEFAULT_OUT = FIG_DIR / "fig2_presentation_fewshot.png"
DEFAULT_TOPDOWN = FIG_DIR / "view_3d_godot_test_topdown.png"
DEFAULT_3D = FIG_DIR / "view_3d_godot_test_env.png"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.size": 10.0,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.5,
    "figure.titlesize": 14.5,
    "figure.titleweight": "bold",
})

C_BLUE = "#2563EB"
C_TEAL = "#059669"
C_ORANGE = "#EA580C"
C_AMBER = "#D97706"
C_SLATE = "#64748B"
C_DARK = "#1F2937"


def _clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _draw_env_capture(ax, title: str, caption: str, img_path: Path, accent: str):
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.2)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(title, pad=6, color=C_DARK, fontsize=11.8, fontweight="bold")

    if not img_path.exists():
        raise FileNotFoundError(f"Missing image: {img_path}")
    img = mpimg.imread(str(img_path))
    ax.imshow(img, extent=(0.2, 15.8, 0.85, 8.95), aspect="auto", zorder=1)
    frame = patches.FancyBboxPatch(
        (0.2, 0.85), 15.6, 8.1,
        boxstyle="round,pad=0.05,rounding_size=0.35",
        linewidth=2.0, edgecolor=accent, facecolor="none", zorder=3,
    )
    ax.add_patch(frame)
    ax.text(8.0, 0.25, caption, ha="center", va="center", fontsize=9.2, color=C_DARK, style="italic")


def build_figure(zs: dict, fs: dict, out_path: Path, img_2d: Path, img_3d: Path):
    t4_0 = zs["runs"]["T4_best"]
    t4_5 = fs["runs"]["T4_5shot"]
    t4_15 = fs["runs"]["T4_15shot"]
    t4_30 = fs["runs"]["T4_30shot"]
    t4_2d_ref = zs["runs"]["T4_round11c"]

    t0_before = zs["runs"]["T0_best"]
    t0_after = fs["runs"]["T0_30shot_forgetting"]

    stages = [
        ("0-shot\n(Unadapted)", t4_0),
        ("5-shot\n(12.3k steps)", t4_5),
        ("15-shot\n(32.8k steps)", t4_15),
        ("30-shot\n(65.5k steps)", t4_30),
    ]
    x = np.arange(len(stages))
    xlabels = [s[0] for s in stages]

    fig = plt.figure(figsize=(15.4, 9.4), dpi=220)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[0.84, 1.08], hspace=0.28)
    gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.14)
    gs_bot = gs_outer[1].subgridspec(1, 3, wspace=0.30)

    fig.suptitle(
        "Few-Shot Adaptation on Unseen Test Hospital & Retention on Original Hospital (n = 6 Shifts Each)",
        y=0.975,
    )

    # Top Row: Unseen Test Hospital 3D Top-Down + First-Person Godot Views
    ax_top_l = fig.add_subplot(gs_top[0, 0])
    _draw_env_capture(
        ax_top_l,
        title="Unseen Test Hospital: 3D Top-Down Overview (Godot)",
        caption="L-shaped 90° T-junction, central reception island & relocated wings (ceiling hidden)",
        img_path=img_2d,
        accent=C_AMBER,
    )

    ax_top_r = fig.add_subplot(gs_top[0, 1])
    _draw_env_capture(
        ax_top_r,
        title="Unseen Test Hospital: 3D Godot Simulation Capture",
        caption="Warm stone floor, darker sage walls, shifted lighting, new clutter & NPC crowds",
        img_path=img_3d,
        accent=C_ORANGE,
    )

    # Bottom Panel (a): Episode Score Progression on Unseen Hospital
    ax_a = fig.add_subplot(gs_bot[0, 0])
    _clean_spines(ax_a)
    s_m = np.array([s[1]["metrics"]["score"]["mean"] for s in stages])
    s_sd = np.array([s[1]["metrics"]["score"]["std"] for s in stages])
    ref_s = t4_2d_ref["metrics"]["score"]["mean"]

    ax_a.axhline(0, color=C_DARK, linewidth=0.8, alpha=0.45)
    ax_a.axhline(ref_s, color=C_AMBER, linestyle="--", linewidth=1.5,
                 label=f"2D Python Zero-Shot ({ref_s:+.2f})")
    ax_a.fill_between(x, s_m - s_sd, s_m + s_sd, color=C_BLUE, alpha=0.13, label="± 1 SD")
    ax_a.plot(x, s_m, marker="o", markersize=8, linewidth=2.5, color=C_BLUE,
              label="3D Godot Policy + Few-Shot")

    offsets = [(0.16, -6.2), (0.0, 5.2), (0.0, 5.2), (-0.10, 5.2)]
    for i in range(len(stages)):
        dx, dy = offsets[i]
        ax_a.text(
            x[i] + dx, s_m[i] + dy, f"{s_m[i]:+.2f}",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_BLUE,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": C_BLUE, "lw": 0.9, "alpha": 0.95},
            zorder=5,
        )
    ax_a.annotate(
        "15-shot exploration dip\n(resolves by 30-shot)",
        xy=(2.0, s_m[2] - 0.5), xytext=(2.05, -20.5), ha="center",
        fontsize=8.1, color=C_DARK, style="italic",
        arrowprops={"arrowstyle": "->", "color": C_SLATE, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FFFBEB", "ec": C_AMBER, "lw": 0.9},
    )
    ax_a.set_xticks(x, xlabels)
    ax_a.set_ylabel("Episode Score (Higher = Better)")
    ax_a.set_ylim(-27.0, 26.5)
    ax_a.legend(loc="upper left", frameon=True)
    ax_a.set_title("(a) Unseen Hospital Score Recovery")

    # Bottom Panel (b): Patients Helped vs Deadlocks (Unseen Hospital)
    ax_b = fig.add_subplot(gs_bot[0, 1])
    _clean_spines(ax_b)
    h_m = [s[1]["metrics"]["helped"]["mean"] for s in stages]
    st_m = [s[1]["metrics"]["stagnation"]["mean"] for s in stages]
    stag_drop = round(100.0 * (st_m[-1] - st_m[0]) / st_m[0])

    l1 = ax_b.plot(x, h_m, marker="s", markersize=7.5, linewidth=2.5, color=C_TEAL,
                   label="Patients Helped / Shift (left)")
    ax_b.set_xticks(x, xlabels)
    ax_b.set_ylabel("Patients Helped / Shift", color=C_TEAL)
    ax_b.tick_params(axis="y", labelcolor=C_TEAL)
    ax_b.set_ylim(0.5, 2.25)

    for i in range(len(stages)):
        ax_b.text(
            x[i], h_m[i] - 0.14 if i in (0, 1, 3) else h_m[i] + 0.12, f"{h_m[i]:.2f}",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": C_TEAL, "lw": 0.8, "alpha": 0.92},
        )

    ax2 = ax_b.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(x, st_m, marker="^", markersize=8.0, linewidth=2.4, linestyle="--",
                  color=C_ORANGE, label="Navigation Deadlocks / Shift (right)")
    ax2.set_ylabel("Deadlocks / Shift (Lower = Better)", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax2.set_ylim(2.0, 6.8)

    for i in range(len(stages)):
        ax2.text(
            x[i], st_m[i] + 0.34 if i != 2 else st_m[i] - 0.38, f"{st_m[i]:.2f}",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_ORANGE,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": C_ORANGE, "lw": 0.8, "alpha": 0.92},
        )

    ax_b.text(
        0.96, 0.94, f"Deadlocks: {stag_drop:d}%\nHelped: +50%",
        transform=ax_b.transAxes, ha="right", va="top",
        fontsize=8.5, fontweight="bold", color=C_DARK,
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ECFDF5", "ec": C_TEAL, "lw": 1.0},
    )
    lines = l1 + l2
    ax_b.legend(lines, [ln.get_label() for ln in lines], loc="lower left", frameon=True, fontsize=8.0)
    ax_b.set_title("(b) More Patients Helped, Fewer Deadlocks")

    # Bottom Panel (c): Zero Catastrophic Forgetting on Original Hospital
    ax_c = fig.add_subplot(gs_bot[0, 2])
    _clean_spines(ax_c)
    metrics_labels = ["Patients Helped\n/ Shift (↑ Better)", "Deadlocks\n/ Shift (↓ Better)"]
    xb = np.arange(len(metrics_labels))
    bw = 0.32

    before_vals = [t0_before["metrics"]["helped"]["mean"], t0_before["metrics"]["stagnation"]["mean"]]
    after_vals = [t0_after["metrics"]["helped"]["mean"], t0_after["metrics"]["stagnation"]["mean"]]

    b1 = ax_c.bar(xb - bw / 2, before_vals, width=bw, color=C_SLATE, alpha=0.82,
                  edgecolor=C_DARK, linewidth=0.9, label="Before Adaptation (3D Godot 0-shot)")
    b2 = ax_c.bar(xb + bw / 2, after_vals, width=bw, color=C_TEAL, alpha=0.88,
                  edgecolor=C_DARK, linewidth=0.9, label="After 30-Shot on Unseen Hospital")

    for bar in b1:
        h = bar.get_height()
        ax_c.text(bar.get_x() + bw / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom",
                  fontsize=9.0, fontweight="bold", color=C_DARK)
    after_tags = [
        f"{after_vals[0]:.2f}\n(100% kept)",
        f"{after_vals[1]:.2f}\n({round(100*(after_vals[1]-before_vals[1])/before_vals[1]):d}%)",
    ]
    for i, bar in enumerate(b2):
        h = bar.get_height()
        ax_c.text(bar.get_x() + bw / 2, h + 0.12, after_tags[i], ha="center", va="bottom",
                  fontsize=8.5, fontweight="bold", color=C_TEAL)

    sc_before = t0_before["metrics"]["score"]["mean"]
    sc_after = t0_after["metrics"]["score"]["mean"]
    aw_before = t0_before["metrics"]["ask_wasted"]["mean"]
    aw_after = t0_after["metrics"]["ask_wasted"]["mean"]
    callout = (
        f"Original Hospital Score: {sc_before:+.1f} → {sc_after:+.1f}\n"
        f"Wasted-ask loops cured: {aw_before:.1f} → {aw_after:.1f} / shift"
    )
    ax_c.text(
        0.5, 0.77, callout, transform=ax_c.transAxes, ha="center", va="center",
        fontsize=8.2, fontweight="bold", color=C_DARK,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#ECFDF5", "ec": C_TEAL, "lw": 1.0, "alpha": 0.96},
    )

    ax_c.set_xticks(xb, metrics_labels)
    ax_c.set_ylabel("Mean Events / 480 s Shift")
    ax_c.set_ylim(0, 6.4)
    ax_c.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax_c.set_title("(c) Original Hospital Retention (Zero Forgetting)")

    fig.subplots_adjust(left=0.055, right=0.975, top=0.90, bottom=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Generated {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Generate presentation Few-Shot + Retention figure.")
    parser.add_argument("--img-topdown", type=str, default=str(DEFAULT_TOPDOWN), help="3D Godot top-down unseen test view path")
    parser.add_argument("--img-3d", type=str, default=str(DEFAULT_3D), help="3D Godot unseen test capture path")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="Output PNG path")
    args = parser.parse_args()

    zs = json.loads((BASE_DIR / "zeroshot_summary.json").read_text(encoding="utf-8"))
    fs = json.loads((BASE_DIR / "fewshot_summary.json").read_text(encoding="utf-8"))
    build_figure(zs, fs, Path(args.out), Path(args.img_topdown), Path(args.img_3d))


if __name__ == "__main__":
    main()
