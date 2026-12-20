"""Runtime trade-off figures for Chapter 5 (reads runtime_bench.json + accuracy JSONs).
Writes latex/figures/vision/runtime_latency.png and runtime_tradeoff.png."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from vision_report_figures import AQUA, BLUE, EV, FIG, MUTED, ORANGE, TEXT, j, plt, role  # noqa: E402

B = json.loads((EV / "runtime_bench.json").read_text())["results"]
R = {(r["tag"], r["device"]): r for r in B}
TAGS = ["v6", "M2", "R2", "T2", "T2b"]
GROUP = {"v6": ORANGE, "M2": AQUA, "R2": BLUE, "T2": BLUE, "T2b": BLUE}
ACC_FILE = {"v6": "Z_sim_v6", "M2": "M2_bushle_f0", "R2": "R2_coco_f10_s0", "T2": "T2_yolo26s",
            "T2b": "T2b_yolo26s_bushle"}
DEV = [("mps", "Apple M4 GPU (MPS)"), ("cpu", "CPU 8 luồng (mặc định)"), ("cpu4", "CPU 4 luồng (proxy robot)")]


def e2e(tag, dev, key="p50"):
    """End-to-end detect() latency on the 100 real test frames (the robot's domain)."""
    return R[(tag, dev)]["real"]["e2e_ms"][key]


def fig_latency():
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), sharey=True)
    for ax, (dev, title) in zip(axes, DEV):
        p50 = [e2e(t, dev) for t in TAGS]
        p95 = [e2e(t, dev, "p95") for t in TAGS]
        bars = ax.bar(TAGS, p50, 0.62, color=[GROUP[t] for t in TAGS], edgecolor="white", linewidth=2)
        ax.scatter(TAGS, p95, marker="_", s=180, color=TEXT, linewidths=1.6, zorder=3)
        for b, v, q in zip(bars, p50, p95):
            ax.text(b.get_x() + b.get_width() / 2, q + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8,
                    color=TEXT)
        ax.set_title(title, fontsize=9.5, color=TEXT)
        ax.set_ylim(0, 68)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Độ trễ end-to-end, ảnh thật (ms)")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    fig.legend(handles=[Patch(color=ORANGE, label="Mô phỏng (v6)"), Patch(color=AQUA, label="Lai (M2)"),
                        Patch(color=BLUE, label="Thực tế (R2, T2, T2b)"),
                        Line2D([], [], color=TEXT, marker="_", ls="", ms=12, label="p95 (cột = p50)")],
               loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "runtime_latency.png")
    plt.close(fig)


OFF = {("real", "R2"): (7, 2), ("real", "M2"): (-7, -4), ("real", "T2"): (-7, 3), ("real", "T2b"): (7, -8),
       ("sim", "v6"): (-7, 2), ("sim", "M2"): (7, 2)}


def fig_tradeoff():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharex=True)
    for ax, dom, lab in ((axes[0], "real", "mAP@50 ảnh thật Hale485 (%)"), (axes[1], "sim", "mAP@50 mô phỏng Godot (%)")):
        for t in TAGS:
            x, y = e2e(t, "cpu4"), role(ACC_FILE[t], dom)
            ax.scatter(x, y, s=70, color=GROUP[t], edgecolor="white", linewidth=2, zorder=3)
            off = OFF.get((dom, t), (7, -3))
            ax.annotate(t, (x, y), xytext=off, textcoords="offset points", fontsize=8.5, color=TEXT,
                        ha="right" if off[0] < 0 else "left")
        ax.set_ylabel(lab)
        ax.set_xlabel("Độ trễ p50 trên CPU 4 luồng (ms)")
        ax.set_ylim(0, 100)
        ax.set_xlim(15, 55)
    for ax, thr in ((axes[0], 85), (axes[1], 90)):
        ax.axhline(thr, ls="--", color=MUTED, lw=1)
        ax.text(34, thr - 2, f"ngưỡng {thr}%", fontsize=8, color=MUTED, va="top")
    fig.tight_layout()
    fig.savefig(FIG / "runtime_tradeoff.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_latency()
    fig_tradeoff()
    print("ok")
