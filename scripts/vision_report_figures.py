"""Figures for the vision chapter of latex/main.tex (Sim model v6, trade-off model M2, Real model T2b).
Reads experiments/vision_real_first/eval/*.json, writes latex/figures/vision/*.png."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "experiments/vision_real_first/eval"
FIG = ROOT / "latex/figures/vision"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = {"v6": ORANGE, "M2": AQUA, "T2b": BLUE}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})


def j(name):
    return json.loads((EV / f"{name}.json").read_text())


def role(tag, s="real"):
    return 100 * j(tag)["sets"][s]["all"]["map50"]


BT = j("bushle_test_baseline")
GRID_R = {**j("grid_detect_rate"), **j("grid_detect_rate_T2"), **j("grid_detect_rate_M2"),
          **j("grid_detect_rate_T2b"), **j("grid_detect_rate_N1")}
GODOT = {**j("twin_grid_detect"), **j("twin_grid_detect_M2_T2b")}


def fig_overview():
    cats = ["Real cũ\n139 ảnh", "Real bushle\n663 ảnh", "Mô phỏng\n884 ảnh", "Lưới ảnh thật\nbắt được người",
            "Lưới Godot\nđúng vai trò"]
    vals = {
        "v6": [role("Z_sim_v6"), BT["v6"]["map50"], role("Z_sim_v6", "sim"), GRID_R["sim_v6"]["overall"],
               GODOT["v6"]["role_acc"]],
        "M2": [role("M2_bushle_f0"), BT["M2"]["map50"], role("M2_bushle_f0", "sim"), GRID_R["M2"]["overall"],
               GODOT["M2"]["role_acc"]],
        "T2b": [role("T2b_yolo26s_bushle"), BT["T2b"]["map50"], role("T2b_yolo26s_bushle", "sim"),
                GRID_R["T2b"]["overall"], GODOT["T2b"]["role_acc"]],
    }
    names = {"v6": "Mô hình mô phỏng (v6)", "M2": "Mô hình lai (M2)", "T2b": "Mô hình thực tế (T2b)"}
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    w = 0.26
    for i, k in enumerate(vals):
        xs = [x + (i - 1) * (w + 0.02) for x in range(len(cats))]
        bars = ax.bar(xs, vals[k], w, color=C[k], label=names[k], edgecolor="white", linewidth=1.5)
        for b, v in zip(bars, vals[k]):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5,
                    color=TEXT)
    ax.set_xticks(range(len(cats)), cats, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Điểm (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIG / "three_models_overview.png")
    plt.close(fig)


def fig_tradeoff():
    pts = [("v6", "Z_sim_v6", ORANGE), ("v7-Boost", "Z_sim_v7boost", GRAY), ("R2", "R2_coco_f10_s0", GRAY),
           ("R3", "R3_sim_f10_s0", GRAY), ("N1", "N1_mix_r1", GRAY), ("T2", "T2_yolo26s", GRAY),
           ("M2", "M2_bushle_f0", AQUA), ("T2b", "T2b_yolo26s_bushle", BLUE)]
    offsets = {
        "v6": (2.2, 2.2, "left"),
        "v7-Boost": (2.2, -4.5, "left"),
        "N1": (-2.2, 0.5, "right"),
        "R3": (-2.2, -1.8, "right"),
        "M2": (2.0, 1.2, "left"),
        "T2": (2.0, -1.2, "left"),
        "T2b": (2.0, -1.2, "left"),
        "R2": (2.0, -1.2, "left"),
    }
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhspan(90, 100, xmin=0, xmax=1, color=GRID, alpha=0.35, lw=0)
    ax.axvline(85, color=MUTED, lw=0.8, ls="--")
    for name, tag, col in pts:
        x, y = role(tag), role(tag, "sim")
        big = col != GRAY
        ax.scatter(x, y, s=90 if big else 45, color=col, edgecolor="white", linewidth=2, zorder=4 if big else 3)
        dx, dy, ha = offsets.get(name, (1.5, 1.5, "left"))
        ax.annotate(name, (x, y), xytext=(x + dx, y + dy), fontsize=9, color=TEXT, ha=ha)
    ax.set_xlim(0, 105)
    ax.set_ylim(30, 100)
    ax.set_xlabel("mAP@50 trên ảnh thật Hale485, 139 ảnh (%)")
    ax.set_ylabel("mAP@50 trên ảnh mô phỏng Godot, 884 ảnh (%)")
    ax.text(86.2, 33, "Ảnh thật ≥ 85", fontsize=8, color=MUTED)
    ax.text(40, 91, "Mô phỏng ≥ 90", fontsize=8, color=MUTED)
    fig.savefig(FIG / "tradeoff_real_sim.png")
    plt.close(fig)


def fig_curve():
    fr = [10, 25, 50, 100]
    r2 = [role(f"R2_coco_f10_p{p}") for p in fr[:3]] + [role("R2_coco_f10_s0")]
    r3 = [role(f"R3_sim_f10_p{p}") for p in fr[:3]] + [role("R3_sim_f10_s0")]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for ys, col, lab in ((r2, BLUE, "Khởi tạo từ COCO"), (r3, ORANGE, "Khởi tạo từ mô phỏng v6")):
        ax.plot(fr, ys, color=col, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(118, ys[-1], lab, color=TEXT, fontsize=9, va="center")
        for x, y in zip(fr, ys):
            ax.text(x, y + 2.2, f"{y:.0f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(fr, [f"{p}%" for p in fr])
    ax.minorticks_off()
    ax.set_xlim(8, 520)
    ax.set_ylim(50, 100)
    ax.set_xlabel("Lượng ảnh thật dùng để huấn luyện (100% là 744 ảnh)")
    ax.set_ylabel("mAP@50 trên ảnh thật (%)")
    fig.savefig(FIG / "data_curve_coco_vs_sim.png")
    plt.close(fig)


def fig_grid_dist():
    ds = ["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for tag, key, col, lab in (("v6", "sim_v6", ORANGE, "v6"), ("M2", "M2", AQUA, "M2"),
                               ("T2b", "T2b", BLUE, "T2b")):
        ys = [GRID_R[key]["by_dist"][d] for d in ds]
        xs = [float(d) for d in ds]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(6.15, ys[-1], lab, color=TEXT, fontsize=9, va="center")
    ax.set_xlim(0.8, 6.6)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Khoảng cách tới camera (m)")
    ax.set_ylabel("Tỉ lệ ảnh bắt được người (%)")
    fig.savefig(FIG / "real_grid_by_distance.png")
    plt.close(fig)


def godot_pick(d: Path) -> Path:
    for p in sorted((d / "images").iterdir()):
        lab = (d / "labels" / (p.stem + ".txt")).read_text().split("\n")
        cls = [l.split()[0] for l in lab if l.strip()]
        if cls.count("0") >= 1 and cls.count("1") >= 1 and len(cls) <= 6:
            return p
    raise SystemExit("no godot frame with both roles")


def fig_gallery():
    from ultralytics import YOLO
    R = ROOT / "experiments/vision_real_first/runs"
    models = [("v6", ROOT / "models/sim_ref/sim_v6.pt"), ("M2", R / "M2_bushle_f0/weights/best.pt"),
              ("T2b", R / "T2b_yolo26s_bushle/weights/best.pt")]
    old = Path.home() / "Project/Data-Science-Major-Project"
    bt = ROOT / "data/external/bushle_v4/04_yolo_dataset_ready/test/images"
    clean = set(Path(x).name for x in (ROOT / "data/external/bushle_v4_clean/test.txt").read_text().split())
    pick_bt = [p for p in sorted(bt.iterdir()) if p.name in clean and "both" in p.name][7]
    imgs = [("Ảnh thật, tập cũ", sorted((ROOT / "data/external/real_v2_split/test/images").glob("hospital2__*"))[3]),
            ("Ảnh thật, bushle", pick_bt),
            ("Lưới ảnh thật, 5 m", old / "thu-video-3d/Lạc/lac_3a/lac_d5.0_v+45.jpg"),
            ("Godot", godot_pick(old / "data/hospital_env_godot_yolo26/test"))]
    W, H = 330, 250
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
    canvas = Image.new("RGB", (70 + W * len(imgs), 28 + H * len(models)), "white")
    d = ImageDraw.Draw(canvas)
    for c, (title, _) in enumerate(imgs):
        d.text((70 + c * W + 6, 6), title, fill=TEXT, font=font)
    for r, (tag, w) in enumerate(models):
        m = YOLO(str(w))
        names = {int(k): str(v).lower() for k, v in m.names.items()}
        keep = [k for k, v in names.items() if v in ("patient", "doctor")]
        d.text((8, 28 + r * H + H // 2 - 8), tag, fill=TEXT, font=font)
        for c, (_, p) in enumerate(imgs):
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            res = m.predict(im, imgsz=640, conf=0.35, classes=keep, verbose=False, device="mps")[0]
            dd = ImageDraw.Draw(im)
            lw = max(3, im.width // 200)
            for b, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                dd.rectangle(list(b), outline=AQUA if names[int(k)] == "patient" else ORANGE, width=lw)
            im.thumbnail((W - 6, H - 6))
            canvas.paste(im, (70 + c * W + (W - im.width) // 2, 28 + r * H + (H - im.height) // 2))
    canvas.save(FIG / "three_models_gallery.jpg", quality=88)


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
