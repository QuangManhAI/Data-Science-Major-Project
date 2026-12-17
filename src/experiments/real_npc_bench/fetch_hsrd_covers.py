"""Download all HSRD-100 preview covers (10 subjects x 10 poses) and build per-subject contact sheets, plus inspect Ten24/Texel public links."""
from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont

RAW_BASE = "https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main"
PREV_DIR = Path("data/external/hsrd100/preview")
OUT_DIR = Path("experiments/results/real_npc_bench/cover_sheets")
FILES_CSV = Path("experiments/results/real_npc_bench/hsrd_files.csv")
PERSONS_JSONL = Path("experiments/results/real_npc_bench/hsrd_persons.jsonl")


def download_one(item: tuple[str, Path]) -> tuple[str, bool]:
    url, dst = item
    if dst.exists() and dst.stat().st_size > 1000:
        return dst.name, True
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "real-npc-bench/1.0"})
    try:
        with urlopen(req, timeout=30) as resp:
            dst.write_bytes(resp.read())
        return dst.name, True
    except Exception as exc:
        print(f"FAIL {dst.name}: {exc}")
        return dst.name, False


def main() -> None:
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    persons = {
        p["person_id"]: p
        for p in (json.loads(l) for l in PERSONS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    # Parse files.csv to see exact paths for Cover.jpg, LOD1, LOD2, Photos.zip
    rows = list(csv.DictReader(FILES_CSV.open(encoding="utf-8")))
    print("FILES_CSV_COLUMNS:", list(rows[0].keys()) if rows else [])
    cover_tasks: list[tuple[str, Path]] = []
    by_person: dict[str, list[tuple[str, Path]]] = {}
    pose_inventory: dict[str, dict[str, str]] = {}

    for r in rows:
        rel = r.get("path") or r.get("file_path") or r.get("rel_path") or ""
        if not rel:
            for v in r.values():
                if isinstance(v, str) and ("preview/" in v or "data/" in v):
                    rel = v
                    break
        name = Path(rel).name
        if name.endswith("-Cover.jpg"):
            pid = name.split("-")[0]
            pose_id = name.replace("-Cover.jpg", "")
            dst = PREV_DIR / name
            cover_tasks.append((f"{RAW_BASE}/{rel}", dst))
            by_person.setdefault(pid, []).append((pose_id, dst))
        elif "Scan-LOD1.zip" in name or "Scan-LOD2.zip" in name or "Photos.zip" in name:
            pose_id = "-".join(name.split("-")[:3])
            kind = "lod1" if "LOD1" in name else ("lod2" if "LOD2" in name else "photos")
            pose_inventory.setdefault(pose_id, {})[kind] = rel

    # Fallback if preview/ isn't in files.csv: derive from poses.jsonl
    if not cover_tasks:
        poses = [json.loads(l) for l in Path("experiments/results/real_npc_bench/hsrd_poses.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for p in poses:
            pose_id = p["pose_id"]
            pid = p["person_id"]
            rel = f"preview/{pose_id}-Cover.jpg"
            dst = PREV_DIR / f"{pose_id}-Cover.jpg"
            cover_tasks.append((f"{RAW_BASE}/{rel}", dst))
            by_person.setdefault(pid, []).append((pose_id, dst))

    print(f"Downloading/checking {len(cover_tasks)} cover thumbnails...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(download_one, cover_tasks))
    ok = sum(1 for _, s in results if s)
    print(f"Covers ready: {ok}/{len(cover_tasks)}")

    Path("experiments/results/real_npc_bench/hsrd_inventory.json").write_text(
        json.dumps(pose_inventory, indent=2), encoding="utf-8"
    )

    # Create 2 summary contact sheets (5 subjects each, showing all 10 poses per subject)
    pids = sorted(by_person.keys())
    font = ImageFont.load_default()
    for sheet_idx, group in enumerate([pids[:5], pids[5:]]):
        tw, th = 220, 170
        cols = 5
        rows_per_p = 2
        pad = 6
        label_h = 24
        block_h = label_h + rows_per_p * (th + pad)
        canvas = Image.new("RGB", (cols * (tw + pad) + pad, len(group) * (block_h + pad) + pad), (18, 22, 28))
        draw = ImageDraw.Draw(canvas)
        for pi, pid in enumerate(group):
            pm = persons.get(pid, {})
            y_base = pad + pi * (block_h + pad)
            header = f"{pid} | {pm.get('sex')} | {pm.get('ethnicity')} | age {pm.get('age')} | {pm.get('height_cm')}cm | {pm.get('weight')}kg"
            draw.text((pad + 4, y_base + 4), header, fill=(255, 230, 120), font=font)
            plist = sorted(by_person[pid], key=lambda x: x[0])
            for idx, (pose_id, ppath) in enumerate(plist[:10]):
                if not ppath.exists():
                    continue
                rr, cc = divmod(idx, cols)
                x = pad + cc * (tw + pad)
                y = y_base + label_h + rr * (th + pad)
                im = Image.open(ppath).convert("RGB")
                im.thumbnail((tw, th - 16), Image.Resampling.LANCZOS)
                canvas.paste(im, (x + (tw - im.width) // 2, y))
                draw.text((x + 4, y + th - 15), pose_id, fill=(220, 235, 255), font=font)
        out_p = OUT_DIR / f"hsrd_all_subjects_sheet_{sheet_idx + 1}.jpg"
        canvas.save(out_p, quality=88)
        print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
