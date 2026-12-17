"""Downscale HSRD-100 8K diffuse PNG textures to 4K JPEG (quality=92) so Blender needs zero external PIL deps."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
MANIFEST = Path("experiments/results/real_npc_bench/selected_14_candidates.json")


def convert_one(pose_id: str) -> str:
    base = Path(f"data/external/hsrd100/scans/{pose_id}")
    dst_jpg = base / f"{pose_id}_LOD1_4k.jpg"
    if dst_jpg.exists() and dst_jpg.stat().st_size > 100_000:
        return f"CACHED {pose_id} ({dst_jpg.stat().st_size / 1e6:.2f} MB)"
    tex_candidates = sorted(base.glob("**/*_LOD1*diffuse*"))
    if not tex_candidates:
        tex_candidates = sorted(base.glob("**/*.png")) + sorted(base.glob("**/*.jpg"))
    tex_p = tex_candidates[0]
    im = Image.open(tex_p).convert("RGB")
    if max(im.size) > 4096:
        im.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
    im.save(dst_jpg, quality=92, optimize=True)
    return f"OK {pose_id}: {tex_p.name} -> {dst_jpg.name} ({dst_jpg.stat().st_size / 1e6:.2f} MB)"


def main() -> None:
    candidates = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(convert_one, c["pose_id"]) for c in candidates]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
