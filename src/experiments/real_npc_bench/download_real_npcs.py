"""Download 14 selected HSRD-100 real-human candidates (LOD1 mesh + 6 real DSLR photos via HTTP Range requests).

Uses pure-stdlib HTTP Range requests wrapped as a seekable file-like object for Python's `zipfile.ZipFile`
so we extract 6 multi-angle DSLR photos per person (~10 MB) without downloading full 1.5 GB Photos.zip archives.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

RAW_BASE = "https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main"
INV_JSON = Path("experiments/results/real_npc_bench/hsrd_inventory.json")
ZIPS_DIR = Path("data/external/hsrd100/zips")
SCANS_DIR = Path("data/external/hsrd100/scans")
PHOTOS_DIR = Path("data/external/hsrd100/real_photos_5plus")
MANIFEST_OUT = Path("experiments/results/real_npc_bench/selected_14_candidates.json")

# 14 carefully curated upright everyday real-human scans covering ALL 10 distinct individuals in HSRD-100
SELECTED_POSES: list[dict] = [
    {"pose_id": "HSR0028-Body-058", "person_id": "HSR0028", "role_hint": "Young Asian Female (striped shirt + jeans)", "variant": 1},
    {"pose_id": "HSR0028-Body-028", "person_id": "HSR0028", "role_hint": "Young Asian Female (white floral blouse + black pants)", "variant": 2},
    {"pose_id": "HSR0081-Body-020", "person_id": "HSR0081", "role_hint": "Young Asian (floral blouse + jeans)", "variant": 1},
    {"pose_id": "HSR0015-Body-023", "person_id": "HSR0015", "role_hint": "Young Hispanic Female (striped sweater + jeans)", "variant": 1},
    {"pose_id": "HSR0023-Body-029", "person_id": "HSR0023", "role_hint": "Elderly Hispanic Male 62y (navy sweater + jeans)", "variant": 1},
    {"pose_id": "HSR0023-Body-042", "person_id": "HSR0023", "role_hint": "Elderly Hispanic Male 62y (striped polo + beige pants)", "variant": 2},
    {"pose_id": "HSR0027-Body-025", "person_id": "HSR0027", "role_hint": "Middle-Aged Caucasian Female 41y (denim shirt + jeans)", "variant": 1},
    {"pose_id": "HSR0040-Body-037", "person_id": "HSR0040", "role_hint": "Middle-Aged Caucasian Male 50y (grey sweater + jeans)", "variant": 1},
    {"pose_id": "HSR0040-Body-074", "person_id": "HSR0040", "role_hint": "Middle-Aged Caucasian Male 50y (navy T-shirt + shorts)", "variant": 2},
    {"pose_id": "HSR0042-Body-018", "person_id": "HSR0042", "role_hint": "Young African Male 24y (black long-sleeve + pants)", "variant": 1},
    {"pose_id": "HSR0102-Body-043", "person_id": "HSR0102", "role_hint": "Young African Female 22y (purple T-shirt + jeans)", "variant": 1},
    {"pose_id": "HSR0112-Body-036", "person_id": "HSR0112", "role_hint": "Elderly Caucasian 60y (grey cardigan + pants)", "variant": 1},
    {"pose_id": "HSR0112-Body-018", "person_id": "HSR0112", "role_hint": "Elderly Caucasian 60y (olive sweater + dark pants)", "variant": 2},
    {"pose_id": "HSR0161-Body-006", "person_id": "HSR0161", "role_hint": "Elderly African Male 64y (dark zip hoodie + trousers)", "variant": 1},
]


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP Range requests (for remote ZipFile inspection/extraction)."""

    def __init__(self, url: str) -> None:
        self.url = url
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
        if size is None or size < 0:
            end = self.length - 1
        else:
            end = min(self.length - 1, self.pos + size - 1)
        req = Request(
            self.final_url,
            headers={"User-Agent": "real-npc-bench/1.0", "Range": f"bytes={self.pos}-{end}"},
        )
        with urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 10_000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "real-npc-bench/1.0"})
    with urlopen(req, timeout=180) as resp, dst.open("wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def extract_6_real_photos(photos_url: str, out_dir: Path) -> list[str]:
    """Select 6 well-spaced DSLR studio photos (preferring upper-body/face + full-body angles) via Range ZIP."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p.name for p in out_dir.glob("real_*.jpg"))
    if len(existing) >= 5:
        return existing

    rf = HTTPRangeFile(photos_url)
    with zipfile.ZipFile(rf) as zf:
        jpgs = sorted(
            [n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg")) and not Path(n).name.startswith(".")]
        )
        if not jpgs:
            return []
        # HSRD-100 rig numbers cameras around rings (e.g. A..H x 01..16 or Cam001..112):
        # Sample 8 candidate indices spread across lower/mid/upper rings, keep 6 readable upright photos
        n = len(jpgs)
        # Pick indices covering ~10%, 22%, 35%, 50%, 65%, 80% of camera ring (front/45/side/portrait)
        picks = sorted(set(min(n - 1, int(n * frac)) for frac in [0.05, 0.18, 0.32, 0.48, 0.64, 0.80]))
        saved: list[str] = []
        for idx, z_idx in enumerate(picks, start=1):
            member = jpgs[z_idx]
            raw = zf.read(member)
            # Resize max 1280px so photos are crisp for SFace/OSNet/visual tables while staying lightweight (~200 KB)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            # Auto-orient via EXIF if portrait rotated
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)
            im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            cam_tag = Path(member).stem.replace(" ", "_")
            fname = f"real_{idx:02d}_{cam_tag}.jpg"
            im.save(out_dir / fname, quality=90)
            saved.append(fname)
        return saved


def main() -> None:
    inv = json.loads(INV_JSON.read_text(encoding="utf-8"))
    persons = {
        p["person_id"]: p
        for p in (
            json.loads(l)
            for l in Path("experiments/results/real_npc_bench/hsrd_persons.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }

    records = []
    for item in SELECTED_POSES:
        pose_id = item["pose_id"]
        pid = item["person_id"]
        files = inv.get(pose_id, {})
        lod1_rel = files.get("lod1") or f"data/{pid}/{pose_id}/scans/{pose_id}-Scan-LOD1.zip"
        photos_rel = files.get("photos") or f"data/{pid}/{pose_id}/source/{pose_id}-Photos.zip"

        # 1. Download & unpack LOD1 scan
        zip_dst = ZIPS_DIR / f"{pose_id}-Scan-LOD1.zip"
        scan_dir = SCANS_DIR / pose_id
        print(f"[{pose_id}] LOD1 -> {lod1_rel}")
        download_file(f"{RAW_BASE}/{lod1_rel}", zip_dst)
        if not list(scan_dir.glob("**/*.obj")):
            scan_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_dst) as zf:
                zf.extractall(scan_dir)
        objs = sorted(str(p) for p in scan_dir.glob("**/*.obj"))

        # 2. Extract 6 real DSLR photos via HTTP Range
        p_out = PHOTOS_DIR / pose_id
        print(f"[{pose_id}] Extracting 6 real DSLR photos via HTTP Range...")
        real_photos = extract_6_real_photos(f"{RAW_BASE}/{photos_rel}", p_out)
        print(f"  -> objs={len(objs)}, real_photos={len(real_photos)}: {real_photos}")

        records.append({
            **item,
            "demographics": persons.get(pid, {}),
            "lod1_rel": lod1_rel,
            "photos_rel": photos_rel,
            "cover_path": f"data/external/hsrd100/preview/{pose_id}-Cover.jpg",
            "obj_path": objs[0] if objs else "",
            "real_photos_dir": str(p_out),
            "real_photos": real_photos,
        })

    MANIFEST_OUT.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE! Saved {len(records)} candidates -> {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
