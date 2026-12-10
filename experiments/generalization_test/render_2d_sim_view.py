"""Render a 16:9 snapshot of the 2D RL Environment (Training or Unseen Test Hospital Floor 1)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
LAYOUT_TRAIN = ROOT / "src" / "training" / "hospital_layout.json"
LAYOUT_TEST = ROOT / "src" / "training" / "hospital_layout_test.json"
OUT_TRAIN = Path(__file__).resolve().parent / "figures" / "view_2d_python_sim.png"
OUT_TEST = Path(__file__).resolve().parent / "figures" / "view_2d_test_env.png"

ROOM_LABELS_TRAIN = [
    (-8.0, -6.7, "101 / ER"),
    (0.0, -6.7, "110 Clinic"),
    (8.0, -6.7, "112 Clinic"),
    (-9.0, 6.7, "Pharmacy"),
    (0.0, 6.7, "Reception / Cash"),
    (8.5, 6.7, "Elevator"),
    (11.0, -2.0, "WC"),
    (-10.6, 0.0, "Dock"),
]

ROOM_LABELS_TEST = [
    (-8.5, -7.8, "Pharmacy (Moved)"),
    (-0.2, -7.8, "112 Clinic"),
    (5.4, -8.5, "Elevator (Moved)"),
    (10.0, -8.5, "WC"),
    (9.8, -1.9, "110 Clinic\n(West-facing)"),
    (9.8, 7.6, "101 / ER\n(SE Wing)"),
    (-2.5, 5.4, "Reception\nIsland"),
    (-9.6, 6.2, "Waiting"),
    (-8.0, 9.6, "SW Dock\n(Faces N)"),
]


def ray_rect_hit(ox: float, oz: float, dx: float, dz: float, r: dict, max_d: float) -> float:
    x0, x1, z0, z1 = r["x0"], r["x1"], r["z0"], r["z1"]
    tmin, tmax = 0.0, max_d
    for o, d, b0, b1 in ((ox, dx, x0, x1), (oz, dz, z0, z1)):
        if abs(d) < 1e-8:
            if o < b0 or o > b1:
                return max_d
        else:
            t1 = (b0 - o) / d
            t2 = (b1 - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return max_d
    return tmin if tmin >= 0.0 else max_d


def render_layout(test_env: bool = False):
    layout_path = LAYOUT_TEST if test_env else LAYOUT_TRAIN
    out_path = OUT_TEST if test_env else OUT_TRAIN
    layout = json.loads(layout_path.read_text(encoding="utf-8"))

    # Filter Floor 1 rects/npcs
    x_lim = 15.0 if test_env else 13.0
    rects = [r for r in layout["rects"] if -x_lim <= (r["x0"] + r["x1"]) * 0.5 <= x_lim]
    npcs = [n for n in layout["npcs"] if -x_lim <= n["x"] <= x_lim]

    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100, facecolor="#0B1220")
    ax.set_facecolor("#0F172A")

    if test_env:
        ax.set_xlim(-14.2, 14.2)
        ax.set_ylim(11.6, -11.6)
        ax.set_xticks(np.arange(-14, 15, 2))
        ax.set_yticks(np.arange(-10, 12, 2))
    else:
        ax.set_xlim(-12.6, 12.6)
        ax.set_ylim(9.5, -9.5)  # +z = south (bottom), -z = north (top)
        ax.set_xticks(np.arange(-12, 13, 2))
        ax.set_yticks(np.arange(-8, 10, 2))

    ax.set_aspect("equal")
    ax.grid(True, color="#1E293B", linewidth=0.8, linestyle="-", zorder=0)
    ax.tick_params(colors="#64748B", labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#334155")

    # Walls vs Furniture
    for r in rects:
        w = r["x1"] - r["x0"]
        h = r["z1"] - r["z0"]
        name = r["name"]
        is_wall = "Wall" in name or "Door" in name
        fc = "#475569" if "Wall" in name else ("#94A3B8" if "Door" in name else "#1E3A5F")
        ec = "#CBD5E1" if is_wall else ("#F59E0B" if (test_env and ("Cart" in name or "Wheelchair" in name or "Trolley" in name or "Sign" in name)) else "#38BDF8")
        alpha = 0.95 if is_wall else 0.78
        rect = patches.Rectangle(
            (r["x0"], r["z0"]), w, h,
            facecolor=fc, edgecolor=ec, linewidth=1.0, alpha=alpha, zorder=2,
        )
        ax.add_patch(rect)

    # Room annotations
    labels = ROOM_LABELS_TEST if test_env else ROOM_LABELS_TRAIN
    for rx, rz, lbl in labels:
        ax.text(
            rx, rz, lbl, ha="center", va="center", fontsize=9.2 if test_env else 10.0, fontweight="bold",
            color="#E2E8F0", bbox={"boxstyle": "round,pad=0.22", "fc": "#1E293B", "ec": "#334155", "alpha": 0.90},
            zorder=3,
        )

    # Static / patrolling NPCs from layout
    for npc in npcs:
        is_staff = npc.get("role") in ("nurse", "doctor") or "MedicalStaff" in npc.get("name", "")
        col = "#38BDF8" if is_staff else "#64748B"
        ax.scatter([npc["x"]], [npc["z"]], s=90, color=col, edgecolor="white", linewidth=1.0, zorder=4)
        if is_staff:
            lbl_role = "Doctor" if "Doctor" in npc.get("name", "") else "Nurse"
            ax.text(npc["x"], npc["z"] - 0.55, lbl_role, ha="center", va="bottom",
                    fontsize=8.3, color="#7DD3FC", fontweight="bold", zorder=4)

    if test_env:
        # Robot navigating around 90-deg T-junction toward Clinic Wing / 110
        rob_x, rob_z, yaw = 1.6, -1.0, 0.0  # heading +x toward 90-deg corner into E-W wing
        pat_x, pat_z = 0.0, -1.0
        goal_x, goal_z = 9.8, -0.5
        path_xs = [1.6, 5.2, 6.2, 9.8]
        path_zs = [-1.0, -1.0, -0.5, -0.5]
        wait_x, wait_z = -7.2, 3.2
        hud = "Unseen Test Hospital | L-Shaped 90° T-Junction + Central Island + Relocated Rooms"
        hud_ec = "#F59E0B"
    else:
        rob_x, rob_z, yaw = -0.3, 0.2, 0.08
        pat_x, pat_z = -1.9, 0.0
        goal_x, goal_z = 8.0, -5.2
        path_xs = [-0.3, 3.2, 6.4, 8.0, 8.0]
        path_zs = [0.2, 0.2, -0.8, -2.5, -5.2]
        wait_x, wait_z = -4.2, 4.6
        hud = "2D Python Sim | 59-D state + 5-sector camera depth (86.4° FOV, 4 m)"
        hud_ec = "#3B82F6"

    ax.plot(path_xs, path_zs, linestyle="--", linewidth=2.2, color="#10B981", alpha=0.9, zorder=3, label="Geodesic Nav Path")
    ax.scatter([goal_x], [goal_z], s=140, marker="*", color="#10B981", edgecolor="white", linewidth=1.0, zorder=5)

    # 5-sector camera depth proxy across exact 86.4-deg HFOV (4.0 m max range)
    fov = math.radians(86.4)
    max_depth_m = 4.0
    angles = np.linspace(yaw - fov / 2, yaw + fov / 2, 15)
    fan_pts = [(rob_x, rob_z)]
    for ang in angles:
        dx, dz = math.cos(ang), math.sin(ang)
        d_hit = max_depth_m
        for r in rects:
            d_hit = min(d_hit, ray_rect_hit(rob_x, rob_z, dx, dz, r, max_depth_m))
        hx, hz = rob_x + dx * d_hit, rob_z + dz * d_hit
        fan_pts.append((hx, hz))
        ax.plot([rob_x, hx], [rob_z, hz], color="#38BDF8", linewidth=0.9, alpha=0.45, zorder=3)
    fan_poly = patches.Polygon(fan_pts, closed=True, facecolor="#38BDF8", alpha=0.14, edgecolor="#38BDF8", linewidth=0.8, zorder=2.5)
    ax.add_patch(fan_poly)

    # Tether line between robot and trailing patient
    ax.plot([pat_x, rob_x], [pat_z, rob_z], color="#F59E0B", linewidth=1.8, linestyle=":", zorder=4)
    ax.scatter([pat_x], [pat_z], s=150, color="#F59E0B", edgecolor="white", linewidth=1.5, zorder=5, label="Needy Patient")
    ax.text(pat_x, pat_z + 0.65, "Patient (trailing)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#FCD34D", zorder=5)

    # Secondary patient waiting in lobby
    ax.scatter([wait_x], [wait_z], s=130, color="#EF4444", edgecolor="white", linewidth=1.3, zorder=5)
    ax.text(wait_x, wait_z + 0.65, "Waiting Patient", ha="center", va="top", fontsize=8.5, color="#FCA5A5", zorder=5)

    # Robot body (r = 0.32 m) + heading arrow
    rob_circle = patches.Circle((rob_x, rob_z), radius=0.42, facecolor="#2563EB", edgecolor="white", linewidth=1.8, zorder=6)
    ax.add_patch(rob_circle)
    ax.arrow(rob_x, rob_z, 0.85 * math.cos(yaw), 0.85 * math.sin(yaw),
             head_width=0.28, head_length=0.25, fc="white", ec="white", zorder=7)
    ax.text(rob_x, rob_z - 0.72, "Robot (r=0.32m)", ha="center", va="bottom",
            fontsize=9, fontweight="bold", color="white", zorder=7)

    ax.text(
        0.015, 0.965, hud, transform=ax.transAxes, ha="left", va="top",
        fontsize=10.0, fontweight="bold", color="#E2E8F0",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#1E293B", "ec": hud_ec, "alpha": 0.92},
        zorder=8,
    )
    ax.legend(loc="lower left", facecolor="#1E293B", edgecolor="#475569", labelcolor="#E2E8F0", fontsize=9)

    fig.subplots_adjust(left=0.04, right=0.98, top=0.97, bottom=0.05)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, facecolor="#0B1220")
    plt.close(fig)
    print(f"Saved view -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Render 2D simulator floorplan snapshots.")
    parser.add_argument("--test-env", action="store_true", help="Render unseen test hospital (hospital_layout_test.json)")
    args = parser.parse_args()
    render_layout(test_env=args.test_env)


if __name__ == "__main__":
    main()
