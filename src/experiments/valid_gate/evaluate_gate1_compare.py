"""Analyze Gate 1 empty-Godot checks and produce side-by-side (Blender | Godot) comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path("experiments/results/valid_gate_v1")
G1_DIR = OUT_DIR / "gate1_renders"


def compute_image_diff(img_b: np.ndarray, img_g: np.ndarray) -> dict[str, float]:
    """Compare center foreground crop brightness/color between Blender and Godot renders."""
    h, w = img_b.shape[:2]
    if img_g.shape[:2] != (h, w):
        img_g = cv2.resize(img_g, (w, h), interpolation=cv2.INTER_AREA)
    # Center person region (exclude outer background wall margin)
    y1, y2 = int(h * 0.15), int(h * 0.90)
    x1, x2 = int(w * 0.35), int(w * 0.65)
    cb = cv2.cvtColor(img_b[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).astype(np.float32)
    cg = cv2.cvtColor(img_g[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).astype(np.float32)
    l_diff = float(abs(cb[:, :, 0].mean() - cg[:, :, 0].mean()) * (100.0 / 255.0))
    chroma_diff = float(np.sqrt((cb[:, :, 1].mean() - cg[:, :, 1].mean()) ** 2 + (cb[:, :, 2].mean() - cg[:, :, 2].mean()) ** 2))
    mae_rgb = float(np.abs(img_b[y1:y2, x1:x2].astype(np.float32) - img_g[y1:y2, x1:x2].astype(np.float32)).mean())
    return {
        "delta_L_star": round(l_diff, 2),
        "delta_chroma_ab": round(chroma_diff, 2),
        "crop_mae_rgb": round(mae_rgb, 2),
    }


def main() -> None:
    g1_metrics_path = G1_DIR / "gate1_metrics.json"
    metrics = json.loads(g1_metrics_path.read_text(encoding="utf-8"))
    summary_rows = []
    side_panels = []
    head_panels = []
    walk_panels = []

    for item in metrics:
        name = item["avatar"]
        b_idle_p = G1_DIR / f"blender_{name}_idle.png"
        g_idle_p = G1_DIR / f"godot_{name}_idle.png"
        g_head_p = G1_DIR / f"godot_{name}_head.png"
        b_walk_p = G1_DIR / f"blender_{name}_walk.png"
        g_walk_p = G1_DIR / f"godot_{name}_walk.png"

        b_idle = cv2.imread(str(b_idle_p))
        g_idle = cv2.imread(str(g_idle_p))
        g_head = cv2.imread(str(g_head_p))
        g_walk = cv2.imread(str(g_walk_p))
        b_walk = cv2.imread(str(b_walk_p))

        diff = compute_image_diff(b_idle, g_idle) if (b_idle is not None and g_idle is not None) else {}

        # Side-by-side (Blender | Godot) labeled image
        if b_idle is not None and g_idle is not None:
            pair = np.hstack([b_idle, g_idle])
            cv2.putText(pair, f"Blender | {name}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)
            cv2.putText(pair, f"Blender | {name}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(pair, f"Godot (Empty Gate 1) | dL*={diff.get('delta_L_star', 0):.1f}", (b_idle.shape[1] + 20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)
            cv2.putText(pair, f"Godot (Empty Gate 1) | dL*={diff.get('delta_L_star', 0):.1f}", (b_idle.shape[1] + 20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            out_pair = G1_DIR / f"compare_{name}_blender_godot.png"
            cv2.imwrite(str(out_pair), pair)
            side_panels.append(cv2.resize(pair, (960, 360)))

        if g_head is not None:
            hp = cv2.resize(g_head, (480, 360))
            cv2.putText(hp, name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
            cv2.putText(hp, name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            head_panels.append(hp)

        if b_walk is not None and g_walk is not None:
            wp = np.hstack([cv2.resize(b_walk, (480, 360)), cv2.resize(g_walk, (480, 360))])
            cv2.putText(wp, f"Walk Blender vs Godot | {name}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
            cv2.putText(wp, f"Walk Blender vs Godot | {name}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            walk_panels.append(wp)

        # Evaluate checklist automatically where quantitative, combine with visual audit
        h_ok = 1.5 <= item["height_m"] <= 1.8 and abs(item["aabb_min_y"]) < 0.03
        ib = item.get("idle_bones", {})
        eye_z = 0.5 * (ib.get("LeftEye", [0, 0, 0])[2] + ib.get("RightEye", [0, 0, 0])[2])
        head_z = ib.get("Head", [0, 0, 0])[2]
        head_y = ib.get("Head", [0, 0, 0])[1]
        hips_y = ib.get("Hips", [0, 0, 0])[1]
        facing_ok = (eye_z > head_z) and (head_y > hips_y > 0.4)
        mats = item.get("materials", [])
        tex_ok = len(mats) > 0 and all(m.get("has_mat") and m.get("has_albedo") and m.get("has_normal") for m in mats)
        wb = item.get("walk_bones", {})
        lf_z = wb.get("LeftFoot", [0, 0, 0])[2]
        rf_z = wb.get("RightFoot", [0, 0, 0])[2]
        rig_ok = "idle" in item.get("animations", []) and "walk" in item.get("animations", []) and abs(lf_z - rf_z) > 0.10

        summary_rows.append({
            "avatar": name,
            "height_m": round(item["height_m"], 4),
            "aabb_min_y": round(item["aabb_min_y"], 5),
            "scale_pass": h_ok,
            "facing_pass": facing_ok,
            "eye_ahead_head_z": round(eye_z - head_z, 4),
            "texture_pass": tex_ok,
            "rig_pass": rig_ok,
            "walk_foot_stride_dz": round(abs(lf_z - rf_z), 4),
            "has_bip01_head": item["has_bip01_head"],
            "has_head": item["has_head"],
            "blender_godot_diff": diff,
        })

    if side_panels:
        cv2.imwrite(str(G1_DIR / "gate1_summary_grid.png"), np.vstack(side_panels))
    if head_panels:
        cv2.imwrite(str(G1_DIR / "gate1_head_grid.png"), np.hstack(head_panels))
    if walk_panels:
        cv2.imwrite(str(G1_DIR / "gate1_walk_grid.png"), np.vstack(walk_panels))

    out_summary = OUT_DIR / "gate1_summary.json"
    out_summary.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"WROTE {out_summary} ({len(summary_rows)} avatars)")


if __name__ == "__main__":
    main()
