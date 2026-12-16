"""Detection rate (and role) on the Godot distance/angle grids: one character per frame,
rendered at 1-6 m and view angles 0..180. Same hit rule as grid_detect_rate.py (a patient/doctor
box with conf >= 0.25 and height >= 5% of the image). Role is the class of the most confident
box and is scored only for characters whose role is known from their name (medical_* = doctor,
patient_* = patient). Frames are de-duplicated by (character, pose, distance, angle).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from ultralytics import YOLO

OLD = Path.home() / "Project/Data-Science-Major-Project"
DIRS = [OLD / "data/scans/ha_v2/bench_sim", OLD / "data/scans/lac_eval/bench_sim",
        OLD / "data/scans/nhat_v2_eval/bench_sim",
        OLD / ".claude/worktrees/antigravity/data/scans/thuan_eval/bench_v5", OLD / "data/scans/cap_huy_bench"]
TWINS = {"ha_v2", "lac", "nhat_v2", "thuan", "human_m06", "patient_m02"}
PAT = re.compile(r"^(.+?)(?:_(idle|walk))?_d(\d\.\d)_v([-+]?\d+)\.png$")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def role_of(ch: str) -> int | None:
    return 1 if ch.startswith("medical_") else 0 if ch.startswith("patient_") else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="tag=path")
    ap.add_argument("--out", type=Path, default=Path("experiments/vision_real_first/eval/twin_grid_detect.json"))
    a = ap.parse_args()
    seen, files = set(), []
    for d in DIRS:
        for p in sorted(d.glob("*.png")):
            m = PAT.match(p.name)
            if not m:
                continue
            ch, pose, dist, ang = m.group(1), m.group(2) or "idle", float(m.group(3)), int(m.group(4))
            key = (ch, pose, dist, ang)
            if key not in seen:
                seen.add(key)
                files.append((ch, pose, dist, ang, p))
    print(f"{len(files)} frames, {len({f[0] for f in files})} characters")
    res = {}
    for spec in a.models:
        tag, path = spec.split("=", 1)
        model = YOLO(path)
        names = {int(k): str(v).lower() for k, v in model.names.items()}
        keep = [k for k, v in names.items() if v in ("patient", "doctor")]
        rows = []
        for ch, pose, dist, ang, p in files:
            r = model.predict(str(p), imgsz=640, conf=0.25, classes=keep, device=DEVICE, verbose=False)[0]
            h = r.orig_shape[0]
            bx = [(float(c), int(k)) for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                                    r.boxes.cls.cpu().numpy()) if (b[3] - b[1]) / h >= 0.05]
            hit = bool(bx)
            pred = names[max(bx)[1]] if bx else None
            gt = role_of(ch)
            rows.append({"ch": ch, "grp": "twin" if ch in TWINS else "npc", "dist": dist, "ang": ang, "hit": hit,
                         "role_ok": None if gt is None else (hit and pred == ("doctor" if gt else "patient"))})
        pct = lambda v, k="hit": round(100 * sum(bool(r[k]) for r in v) / len(v), 1)  # noqa: E731
        grp = lambda key: {str(k): pct(v) for k, v in sorted(_g(rows, key).items())}  # noqa: E731
        rr = [r for r in rows if r["role_ok"] is not None]
        res[tag] = {"n": len(rows), "overall": pct(rows), "by_group": grp("grp"), "by_char": grp("ch"),
                    "by_dist": grp("dist"), "by_angle": grp("ang"), "role_n": len(rr), "role_acc": pct(rr, "role_ok")}
        print(tag, res[tag]["overall"], res[tag]["by_group"], "role", res[tag]["role_acc"], res[tag]["by_dist"])
    a.out.write_text(json.dumps(res, indent=2))


def _g(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return g


if __name__ == "__main__":
    main()
