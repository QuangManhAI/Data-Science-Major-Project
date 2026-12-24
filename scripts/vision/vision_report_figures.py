"""Figures for the vision chapter of latex/main.tex (Sim model v6, trade-off model M2, Real model T2b).
Reads experiments/vision_real_first/eval/*.json, writes latex/figures/vision/*.png."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "experiments/vision_real_first/eval"
FIG = ROOT / "latex/figures/vision"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8c8c8c"
DARK_GRAY = "#525252"
TEXT, MUTED, GRID = "#191919", "#555555", "#e2e2e2"
C = {"v6": ORANGE, "M2": AQUA, "T2b": BLUE}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})


def vn_num(v: float, decimals: int = 1) -> str:
    return f"{v:.{decimals}f}".replace(".", ",")


def j(name: str):
    return json.loads((EV / f"{name}.json").read_text())


def role(tag: str, s: str = "real") -> float:
    return 100.0 * j(tag)["sets"][s]["all"]["map50"]


def role_ci(tag: str, s: str = "real") -> tuple[float, float]:
    lo, hi = j(tag)["sets"][s]["all"]["role_ci95"]
    return 100.0 * lo, 100.0 * hi


BT = j("bushle_test_baseline")
GRID_R = {**j("grid_detect_rate"), **j("grid_detect_rate_T2"), **j("grid_detect_rate_M2"),
          **j("grid_detect_rate_T2b"), **j("grid_detect_rate_N1")}
GODOT = {**j("twin_grid_detect"), **j("twin_grid_detect_M2_T2b")}


def fig_overview() -> None:
    cats = [
        "Hale485 (139 ảnh)\nmAP@50 (2 lớp)",
        "bushle v4 (663 ảnh)\nmAP@50 (2 lớp)",
        "Mô phỏng (884 ảnh)\nmAP@50 (2 lớp)",
        "Lưới ảnh thật\nPhát hiện (n=683)",
        "Lưới Godot\nPhân vai (n=1.008)",
    ]
    model_tags = {"v6": "Z_sim_v6", "M2": "M2_bushle_f0", "T2b": "T2b_yolo26s_bushle"}
    vals = {
        "v6": [role("Z_sim_v6"), BT["v6"]["map50"], role("Z_sim_v6", "sim"),
               GRID_R["sim_v6"]["overall"], GODOT["v6"]["role_acc"]],
        "M2": [role("M2_bushle_f0"), BT["M2"]["map50"], role("M2_bushle_f0", "sim"),
               GRID_R["M2"]["overall"], GODOT["M2"]["role_acc"]],
        "T2b": [role("T2b_yolo26s_bushle"), BT["T2b"]["map50"], role("T2b_yolo26s_bushle", "sim"),
                GRID_R["T2b"]["overall"], GODOT["T2b"]["role_acc"]],
    }
    # Bootstrap 95% CI from JSON only where role_ci95 is stored (Hale485 and Mô phỏng).
    cis: dict[str, list[tuple[float, float] | None]] = {}
    for k, tag in model_tags.items():
        cis[k] = [role_ci(tag, "real"), None, role_ci(tag, "sim"), None, None]

    names = {"v6": "Mô hình mô phỏng (v6)", "M2": "Mô hình lai (M2)", "T2b": "Mô hình thực tế (T2b)"}
    hatches = {"v6": "///", "M2": "...", "T2b": ""}

    fig, ax = plt.subplots(figsize=(8.8, 4.15))
    w = 0.27
    gap = 0.015
    for i, k in enumerate(("v6", "M2", "T2b")):
        xs = [x + (i - 1) * (w + gap) for x in range(len(cats))]
        bars = ax.bar(
            xs,
            vals[k],
            w,
            color=C[k],
            label=names[k],
            edgecolor="white",
            linewidth=0.9,
            hatch=hatches[k],
            zorder=3,
        )
        for b, v, ci in zip(bars, vals[k], cis[k]):
            xc = b.get_x() + b.get_width() / 2
            top_y = v
            if ci is not None:
                lo, hi = ci
                yerr = [[max(0.0, v - lo)], [max(0.0, hi - v)]]
                ax.errorbar(
                    xc, v, yerr=yerr, fmt="none", ecolor="#222222",
                    elinewidth=1.0, capsize=2.6, capthick=1.0, zorder=4,
                )
                top_y = hi
            ax.text(
                xc, top_y + 1.6, vn_num(v, 1),
                ha="center", va="bottom", fontsize=7.8, color=TEXT, fontweight="normal",
            )
    ax.set_xticks(range(len(cats)), cats, fontsize=8.0)
    ax.set_ylim(0, 111)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(val)}"))
    ax.set_ylabel("Điểm / tỉ lệ (%)", fontsize=9.8)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9.0, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              handlelength=1.8, columnspacing=1.6)
    fig.text(
        0.5, -0.055,
        "CI bootstrap 95% (role_ci95) cho Hale485 và Mô phỏng; 3 nhóm còn lại không lưu CI. "
        "Lưới Godot: 1.008/1.252 khung có nhãn vai trò (9 nhân vật).",
        ha="center", va="top", fontsize=7.8, color=MUTED,
    )
    fig.savefig(FIG / "three_models_overview.png")
    plt.close(fig)


def fig_tradeoff() -> None:
    # (name, eval_tag, color, marker, is_selected)
    pts = [
        ("v6", "Z_sim_v6", ORANGE, "o", True),
        ("v7-Boost", "Z_sim_v7boost", DARK_GRAY, "D", False),
        ("R2", "R2_coco_f10_s0", GRAY, "o", False),
        ("R3", "R3_sim_f10_s0", GRAY, "o", False),
        ("N1", "N1_mix_r1", GRAY, "o", False),
        ("T2", "T2_yolo26s", GRAY, "o", False),
        ("M2", "M2_bushle_f0", AQUA, "s", True),
        ("T2b", "T2b_yolo26s_bushle", BLUE, "^", True),
    ]
    offsets = {
        "v6": (4.8, 3.0, "left"),
        "v7-Boost": (5.8, -6.8, "left"),
        "N1": (-4.0, 0.8, "right"),
        "R3": (-2.6, -1.6, "right"),
        "M2": (2.3, 0.9, "left"),
        "T2": (2.3, -0.8, "left"),
        "T2b": (2.5, -0.8, "left"),
        "R2": (2.3, -0.8, "left"),
    }
    coords = {name: (role(tag), role(tag, "sim")) for name, tag, *_ in pts}

    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    ax.axhspan(90, 100, color="#cfdbe6", alpha=0.55, lw=0, zorder=0)
    ax.axhline(90, color="#7d90a3", lw=0.8, ls=":", zorder=1)
    ax.axvline(85, color=MUTED, lw=0.9, ls="--", zorder=1)

    for name, _, col, mk, sel in pts:
        x, y = coords[name]
        if name == "v7-Boost":
            ax.scatter(x, y, s=115, facecolors="none", edgecolors=DARK_GRAY, marker=mk,
                       linewidths=1.6, zorder=5)
        elif sel:
            ax.scatter(x, y, s=105 if mk != "^" else 120, color=col, marker=mk,
                       edgecolor="white", linewidth=1.6, zorder=4)
        else:
            ax.scatter(x, y, s=48, color=col, marker=mk,
                       edgecolor="white", linewidth=1.1, zorder=3)

        dx, dy, ha = offsets[name]
        if name in ("v6", "v7-Boost"):
            ax.annotate(
                name, (x, y), xytext=(x + dx, y + dy), fontsize=8.6, color=TEXT,
                ha=ha, va="center", fontweight="bold" if sel else "normal",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.75, shrinkA=2, shrinkB=6),
                zorder=6,
            )
        else:
            ax.annotate(
                name, (x, y), xytext=(x + dx, y + dy), fontsize=8.6, color=TEXT,
                ha=ha, va="center", fontweight="bold" if sel else "normal",
                zorder=6,
            )

    # Zoom inset separating v6 (5,76; 93,87) and v7-Boost (5,93; 93,67) at true coordinates.
    rect = Rectangle((4.8, 92.6), 2.1, 2.2, fill=False, edgecolor="#444444", lw=0.85, ls="-", zorder=2)
    ax.add_patch(rect)
    axins = ax.inset_axes([0.16, 0.36, 0.34, 0.35])
    axins.set_facecolor("#f7f9fb")
    vx6, vy6 = coords["v6"]
    vx7, vy7 = coords["v7-Boost"]
    axins.scatter(vx6, vy6, s=105, color=ORANGE, marker="o", edgecolor="white", linewidth=1.4, zorder=4)
    axins.scatter(vx7, vy7, s=110, facecolors="white", edgecolors=DARK_GRAY, marker="D",
                  linewidths=1.8, zorder=5)
    axins.annotate(f"v6\n({vn_num(vx6, 2)}; {vn_num(vy6, 2)})", (vx6, vy6),
                   xytext=(5.30, 94.12), fontsize=7.0, color=TEXT, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, shrinkB=5))
    axins.annotate(f"v7-Boost\n({vn_num(vx7, 2)}; {vn_num(vy7, 2)})", (vx7, vy7),
                   xytext=(5.86, 93.12), fontsize=7.0, color=TEXT, ha="center",
                   arrowprops=dict(arrowstyle="-", color=DARK_GRAY, lw=0.8, shrinkB=5))
    axins.set_xlim(5.22, 6.42)
    axins.set_ylim(92.95, 94.55)
    axins.set_xticks([5.5, 6.0])
    axins.set_yticks([93.0, 93.5, 94.0, 94.5])
    axins.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn_num(v, 1)))
    axins.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn_num(v, 1)))
    axins.tick_params(labelsize=6.9)
    axins.set_title("Phóng to cụm v6 / v7-Boost", fontsize=7.4, color=TEXT, pad=7,
                    bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.9))
    for sp in ("top", "right", "bottom", "left"):
        axins.spines[sp].set_visible(True)
        axins.spines[sp].set_color("#666666")
        axins.spines[sp].set_linewidth(0.8)
    for xy_a, xy_b in [((4.8, 92.6), (5.22, 92.95)), ((6.9, 94.8), (6.42, 94.55))]:
        con = ConnectionPatch(xyA=xy_a, xyB=xy_b, coordsA="data", coordsB="data",
                              axesA=ax, axesB=axins, color="#777777", lw=0.7, ls="--", zorder=2)
        ax.add_artist(con)

    ax.set_xlim(0, 105)
    ax.set_ylim(30, 100)
    ax.set_xlabel("mAP@50 trên ảnh thật Hale485, 139 ảnh (%)", fontsize=9.4)
    ax.set_ylabel("mAP@50 trên ảnh mô phỏng Godot, 884 ảnh (%)\n(trục Y từ 30%)", fontsize=9.1)
    ax.text(86.2, 33.0, "Ảnh thật ≥ 85%", fontsize=7.6, color="#444444",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.text(39.0, 91.3, "Mô phỏng ≥ 90%", fontsize=7.6, color="#3b4c5c")

    leg_handles = [
        Line2D([0], [0], marker="o", color="w", label="v6 (chọn — mô phỏng)",
               markerfacecolor=ORANGE, markersize=8.5),
        Line2D([0], [0], marker="s", color="w", label="M2 (chọn — lai)",
               markerfacecolor=AQUA, markersize=8.0),
        Line2D([0], [0], marker="^", color="w", label="T2b (chọn — thực tế)",
               markerfacecolor=BLUE, markersize=8.8),
        Line2D([0], [0], marker="D", color="w", label="v7-Boost (biến thể 17 lớp)",
               markerfacecolor="none", markeredgecolor=DARK_GRAY, markeredgewidth=1.4, markersize=7.2),
        Line2D([0], [0], marker="o", color="w", label="Ứng viên thử nghiệm khác",
               markerfacecolor=GRAY, markeredgecolor="white", markersize=6.8),
    ]
    ax.legend(handles=leg_handles, loc="lower left", frameon=True, facecolor="white",
              edgecolor=GRID, fontsize=7.5, borderpad=0.5, labelspacing=0.35,
              bbox_to_anchor=(0.015, 0.02))
    fig.savefig(FIG / "tradeoff_real_sim.png")
    plt.close(fig)


def fig_curve() -> None:
    fr = [10, 25, 50, 100]
    r2_tags = [f"R2_coco_f10_p{p}" for p in fr[:3]] + ["R2_coco_f10_s0"]
    r3_tags = [f"R3_sim_f10_p{p}" for p in fr[:3]] + ["R3_sim_f10_s0"]
    r2 = [role(t) for t in r2_tags]
    r3 = [role(t) for t in r3_tags]
    r2_ci = [role_ci(t) for t in r2_tags]
    r3_ci = [role_ci(t) for t in r3_tags]

    # Extra seeds at 100% (s1, s2)
    r2_extra = [role("R2_coco_f10_s1"), role("R2_coco_f10_s2")]
    r3_extra = [role("R3_sim_f10_s1"), role("R3_sim_f10_s2")]

    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    series = [
        (r2, r2_ci, r2_extra, BLUE, "o", "-", "Khởi tạo từ COCO (R2)", +1,
         f"R2 (3 seed 100%: {vn_num(r2[-1])}; {vn_num(r2_extra[0])}; {vn_num(r2_extra[1])}%)"),
        (r3, r3_ci, r3_extra, ORANGE, "^", "--", "Khởi tạo từ mô phỏng v6 (R3)", -1,
         f"R3 (3 seed 100%: {vn_num(r3[-1])}; {vn_num(r3_extra[0])}; {vn_num(r3_extra[1])}%)"),
    ]
    for ys, cis, extras, col, mk, ls, lab, sign, _ in series:
        yerr_lo = [max(0.0, y - lo) for y, (lo, _) in zip(ys, cis)]
        yerr_hi = [max(0.0, hi - y) for y, (_, hi) in zip(ys, cis)]
        ax.errorbar(
            fr, ys, yerr=[yerr_lo, yerr_hi],
            color=col, lw=2.0, ls=ls, marker=mk, ms=7.8,
            markeredgecolor="white", markeredgewidth=1.4,
            ecolor=col, elinewidth=1.1, capsize=3.0, capthick=1.0,
            label=lab, zorder=4,
        )
        # Show s1, s2 at 100% slightly shifted horizontally so all 3 seeds are legible.
        ax.scatter([110, 120], extras, s=30, marker=mk, facecolors="white",
                   edgecolors=col, linewidths=1.3, zorder=5)
        for x, y, (lo, hi) in zip(fr, ys, cis):
            if sign > 0:
                ax.text(x, hi + 1.8, vn_num(y, 1), ha="center", va="bottom",
                        fontsize=8.0, color=TEXT, fontweight="normal")
            else:
                ax.text(x, lo - 2.0, vn_num(y, 1), ha="center", va="top",
                        fontsize=8.0, color=TEXT, fontweight="normal")

    ax.set_xscale("log")
    ax.set_xticks(fr, [f"{p}%" for p in fr])
    ax.minorticks_off()
    ax.set_xlim(7.8, 138)
    ax.set_ylim(0, 109)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Tỉ lệ ảnh thật huấn luyện (%, thang log; 100% = 744 ảnh)", fontsize=9.5)
    ax.set_ylabel("mAP@50 trên ảnh thật Hale485 (%)", fontsize=9.6)

    # Clean legend handles avoiding wide white marker-edge gaps across solid/dashed lines.
    leg_handles = [
        Line2D([0], [0], color=BLUE, lw=2.0, ls="-", marker="o", ms=5.8,
               markerfacecolor=BLUE, markeredgecolor=BLUE,
               label="Khởi tạo từ COCO (R2)"),
        Line2D([0], [0], color=ORANGE, lw=2.0, ls="--", marker="^", ms=6.2,
               markerfacecolor=ORANGE, markeredgecolor=ORANGE,
               label="Khởi tạo từ mô phỏng v6 (R3)"),
        Line2D([0], [0], marker="o", color="w", label="R2 seed phụ (s1, s2) tại 100%",
               markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.2, markersize=5.4),
        Line2D([0], [0], marker="^", color="w", label="R3 seed phụ (s1, s2) tại 100%",
               markerfacecolor="white", markeredgecolor=ORANGE, markeredgewidth=1.2, markersize=5.6),
    ]
    ax.legend(handles=leg_handles, loc="lower right", frameon=True,
              facecolor="white", edgecolor=GRID, fontsize=7.8, borderpad=0.55, handlelength=2.6)
    fig.text(
        0.5, -0.055,
        f"Thanh sai số: CI bootstrap 95% (role_ci95). Dải 3 seed tại 100% — "
        f"COCO: {vn_num(r2[-1])}/{vn_num(r2_extra[0])}/{vn_num(r2_extra[1])}%; "
        f"Sim v6: {vn_num(r3[-1])}/{vn_num(r3_extra[0])}/{vn_num(r3_extra[1])}%.",
        ha="center", va="top", fontsize=7.6, color=MUTED,
    )
    fig.savefig(FIG / "data_curve_coco_vs_sim.png")
    plt.close(fig)


def fig_grid_dist() -> None:
    ds = ["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"]
    xs = [float(d) for d in ds]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))

    specs = [
        ("sim_v6", ORANGE, "^", "-.", 8.0, ORANGE, 1.3, "Mô hình mô phỏng (v6)", 3),
        ("M2", AQUA, "o", "--", 11.2, "white", 2.2, "Mô hình lai (M2)", 4),
        ("T2b", BLUE, "s", "-", 6.0, BLUE, 0.9, "Mô hình thực tế (T2b)", 5),
    ]
    ys_map = {}
    for key, col, mk, ls, ms, mfc, mew, lab, zo in specs:
        ys = [GRID_R[key]["by_dist"][d] for d in ds]
        ys_map[key] = ys
        ax.plot(
            xs, ys, color=col, lw=2.0, ls=ls, marker=mk, ms=ms,
            markerfacecolor=mfc, markeredgecolor="white" if mfc == col else col,
            markeredgewidth=mew, label=lab, zorder=zo,
        )

    # Compact non-overlapping value labels (Vietnamese comma)
    for x, y in zip(xs, ys_map["sim_v6"]):
        ax.text(x, y - 4.2, vn_num(y, 1), ha="center", va="top", fontsize=7.4, color="#a84310")
    for i, (x, y) in enumerate(zip(xs, ys_map["M2"])):
        if i == 0:
            ax.text(x - 0.04, y - 5.2, vn_num(y, 1), ha="center", va="top", fontsize=7.3, color="#007d65")
        elif i == 1:
            # Exact tie with T2b at 2 m (100,0%): annotated once above
            pass
        else:
            ax.text(x, y - 4.2, vn_num(y, 1), ha="center", va="top", fontsize=7.3, color="#007d65")
    for i, (x, y) in enumerate(zip(xs, ys_map["T2b"])):
        txt = "100,0\n(M2=T2b)" if i == 1 else vn_num(y, 1)
        ax.text(x, y + 2.7, txt, ha="center", va="bottom", fontsize=7.0 if i == 1 else 7.3,
                color="#175296")

    ax.set_xticks(xs, [f"{int(x)} m" for x in xs], fontsize=9.0)
    ax.set_xlim(0.65, 6.38)
    ax.set_ylim(0, 113)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Khoảng cách tới camera (m)", fontsize=9.6)
    ax.set_ylabel("Tỉ lệ ảnh phát hiện được người (%)", fontsize=9.6)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID,
              fontsize=8.3, handlelength=2.4, borderpad=0.55)
    fig.text(
        0.5, -0.055,
        "Ghi chú: chỉ vẽ mốc nguyên 1–6 m (lược mốc 1,5 m; tổng n = 683 ảnh gồm cả 1,5 m; JSON không lưu n riêng từng mốc).",
        ha="center", va="top", fontsize=7.6, color=MUTED,
    )
    fig.savefig(FIG / "real_grid_by_distance.png")
    plt.close(fig)


def godot_pick(d: Path) -> Path:
    for p in sorted((d / "images").iterdir()):
        lab = (d / "labels" / (p.stem + ".txt")).read_text().split("\n")
        cls = [l.split()[0] for l in lab if l.strip()]
        if cls.count("0") >= 1 and cls.count("1") >= 1 and len(cls) <= 6:
            return p
    raise SystemExit("no godot frame with both roles")


def _load_ui_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _compose_gallery_canvas(tiles: list[list[Image.Image]], col_titles: list[str], row_titles: list[str]) -> Image.Image:
    W, H = 330, 250
    left_w, top_h, bot_h, pad = 92, 42, 46, 10
    cw = left_w + W * len(col_titles) + pad
    ch = top_h + H * len(row_titles) + bot_h
    canvas = Image.new("RGB", (cw, ch), "white")
    d = ImageDraw.Draw(canvas)
    f_head = _load_ui_font(17, bold=True)
    f_row = _load_ui_font(18, bold=True)
    f_leg = _load_ui_font(15, bold=False)

    for c, title in enumerate(col_titles):
        tw = d.textlength(title, font=f_head)
        x = left_w + c * W + (W - tw) / 2
        d.text((x, 12), title, fill=TEXT, font=f_head)

    for r, (tag, row_imgs) in enumerate(zip(row_titles, tiles)):
        cy = top_h + r * H + H // 2
        tw = d.textlength(tag, font=f_row)
        d.text(((left_w - tw) / 2, cy - 10), tag, fill=TEXT, font=f_row)
        for c, im in enumerate(row_imgs):
            im_copy = im.copy()
            im_copy.thumbnail((W - 10, H - 10))
            px = left_w + c * W + (W - im_copy.width) // 2
            py = top_h + r * H + (H - im_copy.height) // 2
            canvas.paste(im_copy, (px, py))
            d.rectangle([px - 1, py - 1, px + im_copy.width, py + im_copy.height], outline="#b0b0b0", width=1)

    # Bottom color legend bar
    ly = top_h + H * len(row_titles) + 14
    d.line([(left_w, ly - 8), (cw - pad, ly - 8)], fill="#dddddd", width=1)
    items = [
        (AQUA, "Hộp xanh ngọc: patient (lớp 0)"),
        (ORANGE, "Hộp cam: doctor (lớp 1)"),
        (None, "Ngưỡng hiển thị: conf = 0,35 (khác 0,25 khi chấm lưới)"),
    ]
    total_w = sum((26 if col else 0) + d.textlength(txt, font=f_leg) for col, txt in items) + 38 * (len(items) - 1)
    cx = left_w + (W * len(col_titles) - total_w) / 2
    for col, txt in items:
        if col is not None:
            d.rectangle([cx, ly + 1, cx + 18, ly + 15], outline=col, width=3)
            cx += 26
        d.text((cx, ly - 1), txt, fill="#333333", font=f_leg)
        cx += d.textlength(txt, font=f_leg) + 38
    return canvas


def fig_gallery() -> None:
    from ultralytics import YOLO
    R = ROOT / "experiments/vision_real_first/runs"
    models = [("v6", ROOT / "models/sim_ref/sim_v6.pt"), ("M2", R / "M2_bushle_f0/weights/best.pt"),
              ("T2b", R / "T2b_yolo26s_bushle/weights/best.pt")]
    old = Path.home() / "Project/Data-Science-Major-Project"
    bt = ROOT / "data/external/bushle_v4/04_yolo_dataset_ready/test/images"
    clean = set(Path(x).name for x in (ROOT / "data/external/bushle_v4_clean/test.txt").read_text().split())
    pick_bt = [p for p in sorted(bt.iterdir()) if p.name in clean and "both" in p.name][7]
    imgs = [("Ảnh thật, tập cũ", sorted((ROOT / "data/external/real_v2_split/test/images").glob("hospital2__*"))[3]),
            ("Ảnh thật, bushle v4", pick_bt),
            ("Lưới ảnh thật, 5 m", old / "thu-video-3d/Lạc/lac_3a/lac_d5.0_v+45.jpg"),
            ("Godot", godot_pick(old / "data/hospital_env_godot_yolo26/test"))]
    tiles: list[list[Image.Image]] = []
    for _, w in models:
        m = YOLO(str(w))
        names = {int(k): str(v).lower() for k, v in m.names.items()}
        keep = [k for k, v in names.items() if v in ("patient", "doctor")]
        row_imgs: list[Image.Image] = []
        for _, p in imgs:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            res = m.predict(im, imgsz=640, conf=0.35, classes=keep, verbose=False, device="mps")[0]
            dd = ImageDraw.Draw(im)
            lw = max(3, im.width // 200)
            for b, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                dd.rectangle(list(b), outline=AQUA if names[int(k)] == "patient" else ORANGE, width=lw)
            row_imgs.append(im)
        tiles.append(row_imgs)
    canvas = _compose_gallery_canvas(tiles, [t for t, _ in imgs], [t for t, _ in models])
    canvas.save(FIG / "three_models_gallery.jpg", quality=92)


if __name__ == "__main__":
    import sys

    skip_gallery = "--skip-gallery" in sys.argv
    for f in (fig_overview, fig_tradeoff, fig_curve, fig_grid_dist):
        f()
        print("ok", f.__name__)
    if not skip_gallery:
        if (ROOT / "experiments/vision_real_first/runs/M2_bushle_f0/weights/best.pt").is_file():
            fig_gallery()
            print("ok fig_gallery")
        else:
            print("skip fig_gallery (local weights/images not found)")
