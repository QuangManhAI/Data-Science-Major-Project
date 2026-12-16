"""Figures for latex/real_first from experiments/vision_real_first/eval/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "experiments/vision_real_first/eval"
FIG = ROOT / "latex/real_first/figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})


def ev(tag):
    return json.loads((EV / f"{tag}.json").read_text())["sets"]


def role(tag, s="real", sub="all"):
    return 100 * ev(tag)[s][sub]["map50"]


def ci(tag, s="real", sub="all"):
    return [100 * x for x in ev(tag)[s][sub]["role_ci95"]]


def fig_scatter():
    pts = [
        ("Sim v6", role("Z_sim_v6", "sim"), role("Z_sim_v6"), ORANGE, "o", True),
        ("R2, tinh chỉnh từ COCO", role("R2_coco_f10_s0", "sim"), role("R2_coco_f10_s0"), BLUE, "o", True),
        ("R3, tinh chỉnh từ Sim v6", role("R3_sim_f10_s0", "sim"), role("R3_sim_f10_s0"), AQUA, "o", True),
        ("E4 trộn, đã thấy 69/139 ảnh", role("Z_merged_e4", "sim"), role("Z_merged_e4"), YELLOW, "o", False),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for name, x, y, c, m, filled in pts:
        ax.scatter(x, y, s=90, marker=m, facecolor=c if filled else "white", edgecolor=c, linewidth=2, zorder=3)
        off = (8, -22) if name.startswith("R2") else (8, -4)
        ax.annotate(f"{name}\n({x:.1f}; {y:.1f})", (x, y), textcoords="offset points", xytext=off,
                    fontsize=8.5, color=TEXT)
    x2, y2 = role("Z_sim_v6", "sim"), role("R2_coco_f10_s0")
    ax.scatter(x2, y2, s=200, marker="*", color=TEXT, zorder=4)
    ax.annotate("Hai mô hình: v6 trong Godot, R2 ngoài đời\n(93.9; 92.6)", (x2, y2), textcoords="offset points",
                xytext=(-12, 14), ha="right", fontsize=8.5, color=TEXT)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_xlabel("mAP50 vai trò trên ảnh mô phỏng (884 ảnh)")
    ax.set_ylabel("mAP50 vai trò trên ảnh thật (139 ảnh)")
    fig.savefig(FIG / "real_vs_sim.png")
    plt.close(fig)


def fig_curve():
    n = [94, 197, 367, 744]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for tags, name, c in [
        (["R2_coco_f10_p10", "R2_coco_f10_p25", "R2_coco_f10_p50", "R2_coco_f10_s0"], "R2, khởi tạo COCO", BLUE),
        (["R3_sim_f10_p10", "R3_sim_f10_p25", "R3_sim_f10_p50", "R3_sim_f10_s0"], "R3, khởi tạo Sim v6", AQUA),
    ]:
        y = [role(t) for t in tags]
        lo = [y[i] - ci(t)[0] for i, t in enumerate(tags)]
        hi = [ci(t)[1] - y[i] for i, t in enumerate(tags)]
        ax.errorbar(n, y, yerr=[lo, hi], color=c, lw=2, marker="o", ms=7, capsize=3, elinewidth=1)
        ax.annotate(name, (n[-1], y[-1]), textcoords="offset points", xytext=(8, -3), fontsize=9, color=TEXT)
        for xi, yi in zip(n, y):
            ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(-9, -3), ha="right",
                        fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([str(v) for v in n])
    ax.minorticks_off()
    ax.set_xlim(80, 1300)
    ax.set_ylim(50, 100)
    ax.set_xlabel("Số tệp ảnh thật dùng để tinh chỉnh (thang log)")
    ax.set_ylabel("mAP50 vai trò trên ảnh thật")
    fig.savefig(FIG / "data_curve.png")
    plt.close(fig)


def fig_grid():
    g = json.loads((EV / "grid_detect_rate.json").read_text())
    series = [("R2", "R2", BLUE), ("sim_v6", "Sim v6", ORANGE), ("R3", "R3", AQUA), ("merged_E4", "E4 trộn", YELLOW)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, key, xl in [(axes[0], "by_dist", "Khoảng cách (m)"), (axes[1], "by_angle", "Góc xoay của người (độ)")]:
        xs = [x for x in g["coco"][key].keys() if x != "1.5"]  # 1.5 m only in 2 of 11 grids
        xv = [float(x) for x in xs]
        pos = xv if key == "by_dist" else list(range(len(xs)))
        ax.plot(pos, [g["coco"][key][x] for x in xs], color=MUTED, lw=1.5, ls="--")
        ax.annotate("COCO gốc", (pos[-1], g["coco"][key][xs[-1]]), textcoords="offset points", xytext=(4, 4),
                    fontsize=8, color=MUTED)
        ends = []
        for k, name, c in series:
            y = [g[k][key][x] for x in xs]
            ax.plot(pos, y, color=c, lw=2, marker="o", ms=6)
            ends.append([y[-1], name])
        ends.sort(reverse=True)
        for i in range(1, len(ends)):  # keep end labels >= 5 points apart
            ends[i][0] = min(ends[i][0], ends[i - 1][0] - 5)
        for yl, name in ends:
            ax.annotate(name, (pos[-1], yl), textcoords="offset points", xytext=(6, -3), fontsize=8.5, color=TEXT)
        if key == "by_angle":
            ax.set_xticks(pos)
            ax.set_xticklabels([str(int(float(x))) for x in xs])
        ax.set_xlabel(xl)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Tỉ lệ ảnh bắt được người (%)")
    fig.tight_layout()
    fig.savefig(FIG / "grid_dist_angle.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_scatter()
    fig_curve()
    fig_grid()
    print(sorted(p.name for p in FIG.iterdir()))


def fig_twin():
    d = json.loads((EV / "twin_identity.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True, gridspec_kw={"width_ratios": [1.2, 1]})
    people = list(d["twin"]["by_person"])
    lab = {"ha_v2": "ha_v2", "Lac": "Lạc", "Nhat": "Nhật", "Thuan": "Thuận", "Huy": "Huy"}
    x = range(len(people))
    ax = axes[0]
    for off, cond, name, c in [(-0.2, "twin", "Đăng ký bằng nhân vật số", BLUE), (0.2, "real", "Đăng ký bằng ảnh thật", MUTED)]:
        ys = [d[cond]["by_person"][p] for p in people]
        ax.bar([i + off for i in x], ys, width=0.38, color=c, label=name)
        for i, y in zip(x, ys):
            ax.annotate(f"{y:.0f}", (i + off, y), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8, color=TEXT)
    ax.axhline(20, color=ORANGE, lw=1.5, ls="--")
    ax.annotate("Đoán ngẫu nhiên 20%", (len(people) - 0.6, 20), textcoords="offset points", xytext=(0, 4),
                ha="right", fontsize=8, color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels([lab[p] for p in people])
    ax.set_ylabel("Nhận đúng người, hạng 1 (%)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax = axes[1]
    ds = [k for k in d["twin"]["by_dist"] if k != "1.5"]
    for cond, name, c in [("twin", "Nhân vật số", BLUE), ("real", "Ảnh thật", MUTED)]:
        ys = [d[cond]["by_dist"][k] for k in ds]
        ax.plot([float(k) for k in ds], ys, color=c, lw=2, marker="o", ms=6)
        ax.annotate(name, (float(ds[-1]), ys[-1]), textcoords="offset points", xytext=(6, -10 if cond == "twin" else 4),
                    fontsize=8.5, color=TEXT)
    ax.axhline(20, color=ORANGE, lw=1.5, ls="--")
    ax.set_xlabel("Khoảng cách (m)")
    fig.tight_layout()
    fig.savefig(FIG / "twin_identity.png")
    plt.close(fig)


fig_twin()
