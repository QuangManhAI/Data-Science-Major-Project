"""Inspect HSRD-100 DSLR rig camera layout & extract 6 clean face-visible multi-angle real photos per candidate.

Uses HTTP Range requests so we pull only the selected DSLR JPEGs (~1-2 MB each) without downloading 1.5 GB zips.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

RAW_BASE = "https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main"
MANIFEST_IN = Path("experiments/results/real_npc_bench/selected_14_candidates.json")
OUT_DIR = Path("data/external/hsrd100/real_photos_frontal")


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        req = Request(url, method="HEAD", headers={"User-Agent": "real-npc-bench/1.0"})
        with urlopen(req, timeout=30) as resp:
            self.final_url = resp.geturl()
            self.length = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        self.pos = max(0, min(self.length, self.pos))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.length:
            return b""
        end = self.length - 1 if (size is None or size < 0) else min(self.length - 1, self.pos + size - 1)
        req = Request(
            self.final_url,
            headers={"User-Agent": "real-npc-bench/1.0", "Range": f"bytes={self.pos}-{end}"},
        )
        with urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def list_cameras(photos_rel: str) -> list[str]:
    rf = HTTPRangeFile(f"{RAW_BASE}/{photos_rel}")
    with zipfile.ZipFile(rf) as zf:
        return sorted(n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg")) and not Path(n).name.startswith("."))


def extract_selected(pose_id: str, photos_rel: str, wanted_tags: list[str], out_root: Path) -> tuple[str, list[str]]:
    p_dir = out_root / pose_id
    p_dir.mkdir(parents=True, exist_ok=True)
    # Check cache
    existing = sorted(p.name for p in p_dir.glob("*.jpg"))
    if len(existing) >= len(wanted_tags) and all(any(tag in fn for fn in existing) for tag in wanted_tags):
        return pose_id, existing

    rf = HTTPRangeFile(f"{RAW_BASE}/{photos_rel}")
    saved: list[str] = []
    with zipfile.ZipFile(rf) as zf:
        by_tag = {}
        for n in zf.namelist():
            if not n.lower().endswith((".jpg", ".jpeg")) or Path(n).name.startswith("."):
                continue
            stem = Path(n).stem
            tag = stem.split("_")[-1]
            by_tag[tag] = n
        for idx, tag in enumerate(wanted_tags, start=1):
            member = by_tag.get(tag)
            if not member:
                continue
            raw = zf.read(member)
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)).convert("RGB"))
            im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            fname = f"cam_{idx:02d}_{tag}.jpg"
            im.save(p_dir / fname, quality=90)
            saved.append(fname)
    return pose_id, saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true", help="List all camera tags in the first candidate Photos.zip")
    ap.add_argument("--probe", type=str, default="", help="Comma-separated camera tags to download for first candidate only")
    ap.add_argument("--cameras", type=str, default="", help="Comma-separated camera tags to download for all 14 candidates")
    args = ap.parse_args()

    records = json.loads(MANIFEST_IN.read_text(encoding="utf-8"))

    if args.inspect:
        cams = list_cameras(records[0]["photos_rel"])
        tags = [Path(c).stem.split("_")[-1] for c in cams]
        print(f"Total cameras in {records[0]['pose_id']}: {len(cams)}")
        print("Tags:", " ".join(tags))
        return

    if args.probe:
        tags = [t.strip() for t in args.probe.split(",") if t.strip()]
        probe_dir = Path("experiments/results/real_npc_bench/cam_probe")
        pose_id, saved = extract_selected(records[0]["pose_id"], records[0]["photos_rel"], tags, probe_dir)
        print(f"Probe {pose_id} -> {probe_dir / pose_id}: {saved}")
        # Build quick contact sheet for visual verification
        imgs = [Image.open(probe_dir / pose_id / fn) for fn in saved]
        if imgs:
            cols = min(5, len(imgs))
            rows = (len(imgs) + cols - 1) // cols
            cw, ch = 320, 420
            sheet = Image.new("RGB", (cols * cw, rows * ch), (25, 25, 25))
            from PIL import ImageDraw
            draw = ImageDraw.Draw(sheet)
            for i, (im, fn) in enumerate(zip(imgs, saved)):
                r, c = divmod(i, cols)
                im_c = im.copy()
                im_c.thumbnail((cw - 8, ch - 30), Image.Resampling.LANCZOS)
                x0 = c * cw + (cw - im_c.width) // 2
                y0 = r * ch + 26 + (ch - 30 - im_c.height) // 2
                sheet.paste(im_c, (x0, y0))
                draw.text((c * cw + 8, r * ch + 6), fn, fill=(255, 255, 100))
            sheet_p = probe_dir / "probe_sheet.jpg"
            sheet.save(sheet_p, quality=88)
            print(f"Saved probe sheet -> {sheet_p}")
        return

    tags = [t.strip() for t in args.cameras.split(",") if t.strip()]
    if not tags:
        print("Provide --inspect, --probe, or --cameras", file=sys.stderr)
        sys.exit(1)

    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(extract_selected, rec["pose_id"], rec["photos_rel"], tags, OUT_DIR): rec["pose_id"]
            for rec in records
        }
        for fut in as_completed(futs):
            pose_id, saved = fut.result()
            results[pose_id] = saved
            print(f"[{pose_id}] saved {len(saved)} frontal photos: {saved}", flush=True)

    for rec in records:
        pid = rec["pose_id"]
        rec["frontal_photos_dir"] = str(OUT_DIR / pid)
        rec["frontal_photos"] = results.get(pid, [])
    MANIFEST_IN.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated {MANIFEST_IN} with frontal DSLR photos for {len(records)} candidates!")


if __name__ == "__main__":
    main()
