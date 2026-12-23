"""Detection rate on the team's real distance/angle grids (one person per photo).

A photo counts as detected if the model returns at least one person box (patient or doctor
for hospital models, person for COCO) with conf >= 0.25 whose height is >= 5% of the image.
Grid file names carry distance and angle: <name>_d<dist>_v<angle>[_k].<ext>.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO

register_heif_opener()
OLD = Path.home() / "Project/Data-Science-Major-Project"
GRIDS = {
    "Manh": "manh/auto_rename", "Thuan": "Thuận/thuận_3a/auto_rename", "Tien": "Tiên/Tiên_3a/auto_rename",
    "Nhat_1": "Nhật_Sgod/Nhật_3a/auto_rename", "Nhat_2": "thu-video-3d/Nhật/nhat_3a",
    "Lac": "thu-video-3d/Lạc/lac_3a", "Lam": "thu-video-3d/Lâm/lam_3a", "Huy": "thu-video-3d/huy/huy_3a",
    "Thanh_3a": "thu-video-3d/thanh/thanh_3a", "Thanh_3b": "thu-video-3d/thanh/thanh_3b",
    "ha_v2": "data/scans/ha_v2/real_3a",
}
PAT = re.compile(r"_d(\d\.\d)_v([-+]?\d+)")
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="tag=path")
    ap.add_argument("--out", type=Path, default=Path("experiments/vision_real_first/eval/grid_detect_rate.json"))
    args = ap.parse_args()
    files = []
    for who, d in GRIDS.items():
        for p in sorted((OLD / d).iterdir()):
            m = PAT.search(p.name)
            if m and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}:
                files.append((who, float(m.group(1)), int(m.group(2)), p))
    imgs = {}
    for who, dist, ang, p in files:
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        im.thumbnail((1280, 1280))
        imgs[p] = im
    res = {}
    for spec in args.models:
        tag, path = spec.split("=", 1)
        model = YOLO(path)
        names = {int(k): str(v).lower() for k, v in model.names.items()}
        keep = [k for k, v in names.items() if v in ("person", "patient", "doctor")]
        rows = []
        for who, dist, ang, p in files:
            r = model.predict(imgs[p], imgsz=640, conf=0.25, classes=keep, device=DEVICE, verbose=False)[0]
            h = r.orig_shape[0]
            hit = any((b[3] - b[1]) / h >= 0.05 for b in r.boxes.xyxy.cpu().numpy())
            rows.append({"who": who, "dist": dist, "ang": ang, "hit": bool(hit)})
        agg = lambda key: {str(k): round(100 * sum(r["hit"] for r in v) / len(v), 1)  # noqa: E731
                           for k, v in sorted(_group(rows, key).items())}
        res[tag] = {"overall": round(100 * sum(r["hit"] for r in rows) / len(rows), 1), "n": len(rows),
                    "by_person": agg("who"), "by_dist": agg("dist"), "by_angle": agg("ang")}
        print(tag, res[tag]["overall"], res[tag]["by_person"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False))


def _group(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return g


if __name__ == "__main__":
    main()
