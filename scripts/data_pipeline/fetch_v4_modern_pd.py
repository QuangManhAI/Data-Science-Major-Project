#!/usr/bin/env python3
"""Modern Robot-Aligned Harvester for Real `patient (0)` + `doctor (1)` (0% Wikimedia!).

Harvests ONLY modern color indoor hospital/clinic/corridor/waiting-room imagery from 3 clean sources:
  1. `yt_hospital_frames`: Public hospital walkthrough, clinic tour, doctor-patient OSCE/consultation
     videos extracted via `yt-dlp` + `ffmpeg` (1 frame / 5s, intra-video dHash>12 dedup, strict
     `group_id = yt_<video_id>` for zero cross-split video leakage).
  2. `openverse_flickr`: Modern CC-licensed wide/square photos from Flickr via public Openverse API
     (explicitly excluding Wikimedia Commons archival scans).
  3. `openimages_modern` + `hf_modern`: Filtered OpenImages V7 + HF modern datasets (`Simuletic/CCTV`,
     `Falah/wheelchair`, `abhijit1247/male-nurse`), passing Modern Color Gate + Aspect Gate.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.filter_v4_hygiene_dedup import compute_dhash64, hamming_distance
from scripts.data_pipeline.robot_pd_gates import check_frame_aspect_for_robot, check_modern_color_gate

YT_BANNED_TITLE_WORDS = (
    "ambient", "white noise", "asmr", "sound effect", "sleep", "relaxing", "music",
    "minecraft", "roblox", "gta", "sims", "animation", "cartoon", "anime", "blender",
    "surgery live", "open heart", "autopsy", "graphic", "horror", "trailer", "movie",
    "lyric", "podcast", "lecture slides", "powerpoint", "#shorts", "shorts", "childbirth",
    "birth vlog", "c-section", "interview", "webinar", "zoom",
)

YT_SEARCH_QUERIES: list[str] = [
    # 1. Hospital corridors, waiting rooms, reception, tours (ambulatory patients + empty HN!)
    "hospital corridor waiting room walking tour",
    "hospital outpatient clinic waiting area tour",
    "modern hospital interior corridor lobby tour",
    "hospital reception desk lobby patients walking",
    "clinic waiting room patients chairs walkthrough",
    "emergency department hospital tour interior",
    "hospital hallway walking nurse doctor patient",
    "empty hospital corridor waiting room tour",
    "medical center clinic facility tour interior",
    "outpatient department hospital lobby tour",
    # 2. Doctor-patient clinic consultations & OSCE examinations (clean co-occurrence!)
    "doctor patient consultation clinic room OSCE",
    "physical examination doctor patient OSCE stethoscope",
    "general practice doctor examining patient clinic",
    "nurse taking vital signs blood pressure patient clinic",
    "doctor talking to patient examination room",
    "clinical skills examination doctor patient roleplay",
    "medical student doctor patient history taking OSCE",
    "respiratory examination doctor patient OSCE",
    "cardiovascular examination doctor patient OSCE",
    "neurological examination doctor patient clinic",
    "abdominal examination doctor patient OSCE",
    "pediatric clinic doctor examining child patient",
    "orthopedic doctor examining patient clinic",
    "clinic nurse checking patient vitals hospital",
    "outpatient clinic doctor patient visit",
    # 3. Hospital ward rounds, patient care, wheelchair, physical therapy
    "nurse walking with patient hospital hallway",
    "physical therapy patient wheelchair hospital hallway",
    "hospital ward rounds doctors nurses patient room",
    "nurse caring for patient hospital bed room",
    "patient transfer wheelchair hospital physical therapy",
    "gait training physical therapist patient hospital",
    "rehabilitation hospital therapist patient walking",
    "emergency room doctor nurse patient clinical simulation",
    "ICU nurse doctor bedside patient rounds",
    "hospital discharge nurse patient wheelchair",
    "day in the life hospital nurse ward",
    "day in the life doctor hospital rounds",
    "medical team hospital rounds corridor",
    "nursing clinical simulation hospital room",
    "radiology technologist patient hospital room",
    # 4. Vietnamese & Asian hospital real scenes (matches CCTV_HospPerson & CCTV_GiamSat!)
    "bệnh viện hành lang phòng khám bác sĩ bệnh nhân",
    "khám bệnh bác sĩ tư vấn bệnh nhân tại phòng khám",
    "quy trình khám bệnh tại bệnh viện phòng chờ",
    "điều dưỡng chăm sóc bệnh nhân tại bệnh viện",
    "tham quan bệnh viện phòng khám hiện đại",
    "vật lý trị liệu phục hồi chức năng bệnh viện",
]

OPENVERSE_QUERIES: list[tuple[str, bool]] = [
    ("doctor examining patient clinic", False),
    ("nurse patient hospital room", False),
    ("hospital waiting room patients", False),
    ("doctor nurse hospital hallway", False),
    ("patient wheelchair hospital corridor", False),
    ("medical staff hospital clinic", False),
    ("doctor stethoscope patient consultation", False),
    ("physical therapist patient hospital", False),
    ("empty hospital hallway corridor", True),
    ("empty hospital waiting room chairs", True),
    ("empty clinic examination room", True),
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_anchor_hashes(anchor_json: Path | None) -> tuple[set[str], list[int]]:
    if not anchor_json or not anchor_json.is_file():
        return set(), []
    data = json.loads(anchor_json.read_text(encoding="utf-8"))
    shas = set(data.get("sha256", []))
    dhashes = [int(h, 16) if isinstance(h, str) else int(h) for h in data.get("dhash64", [])]
    return shas, dhashes


class CleanPoolWriter:
    """Enforces Modern Color Gate, Aspect Gate, Anchor Zero-Leak, and Global dHash Dedup at ingest."""

    def __init__(
        self,
        out_root: Path,
        anchor_shas: set[str],
        anchor_dhashes: list[int],
        dhash_thresh: int = 8,
    ) -> None:
        self.out_root = out_root
        self.staging_dir = out_root / "01_staging_by_source"
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.anchor_shas = anchor_shas
        self.anchor_dhashes = anchor_dhashes
        self.dhash_thresh = dhash_thresh
        self.seen_shas: set[str] = set()
        self.seen_dhashes: list[int] = []
        self.records: list[dict[str, Any]] = []
        self.stats: dict[str, int] = {
            "saved": 0,
            "drop_decode": 0,
            "drop_aspect": 0,
            "drop_color": 0,
            "drop_anchor_leak": 0,
            "drop_dup": 0,
        }

    def try_add_image(
        self,
        raw_bytes: bytes,
        candidate_id: str,
        source: str,
        group_id: str,
        is_hard_neg_candidate: bool = False,
        extra_dhash_list: list[int] | None = None,
        extra_dhash_thresh: int = 12,
        landscape_only: bool = False,
    ) -> dict[str, Any] | None:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        except Exception:
            self.stats["drop_decode"] += 1
            return None

        ar_ok, _ = check_frame_aspect_for_robot(rgb.width, rgb.height, landscape_only=landscape_only)
        if not ar_ok:
            self.stats["drop_aspect"] += 1
            return None

        col_ok, _, _ = check_modern_color_gate(rgb)
        if not col_ok:
            self.stats["drop_color"] += 1
            return None

        # Normalize resolution (max edge 1280) to keep storage fast and crisp
        if max(rgb.size) > 1280:
            sc = 1280.0 / float(max(rgb.size))
            rgb = rgb.resize((max(32, int(rgb.width * sc)), max(32, int(rgb.height * sc))), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        jpg_bytes = buf.getvalue()
        sha = _sha256_bytes(jpg_bytes)
        dh = compute_dhash64(rgb)

        if sha in self.anchor_shas or any(hamming_distance(dh, ah) <= self.dhash_thresh for ah in self.anchor_dhashes):
            self.stats["drop_anchor_leak"] += 1
            return None
        if sha in self.seen_shas or any(hamming_distance(dh, sh) <= self.dhash_thresh for sh in self.seen_dhashes):
            self.stats["drop_dup"] += 1
            return None
        if extra_dhash_list is not None and any(hamming_distance(dh, eh) <= extra_dhash_thresh for eh in extra_dhash_list):
            self.stats["drop_dup"] += 1
            return None

        src_dir = self.staging_dir / source
        src_dir.mkdir(parents=True, exist_ok=True)
        safe_cid = re.sub(r"[^a-zA-Z0-9_\-]", "_", candidate_id)
        dst = src_dir / f"{safe_cid}.jpg"
        dst.write_bytes(jpg_bytes)

        self.seen_shas.add(sha)
        self.seen_dhashes.append(dh)
        if extra_dhash_list is not None:
            extra_dhash_list.append(dh)

        rec = {
            "candidate_id": safe_cid,
            "source": source,
            "group_id": group_id,
            "path": str(dst.resolve()),
            "width": rgb.width,
            "height": rgb.height,
            "sha256": sha,
            "dhash64": f"{dh:016x}",
            "is_hard_neg_candidate": bool(is_hard_neg_candidate),
        }
        self.records.append(rec)
        self.stats["saved"] += 1
        return rec


def harvest_youtube_hospital_frames(
    writer: CleanPoolWriter,
    target_frames: int = 50,
    max_frames_per_video: int = 12,
    frame_interval_sec: int = 6,
    queries: list[str] | None = None,
    per_query_videos: int = 6,
) -> int:
    """Harvest wide landscape indoor hospital frames from public videos using yt-dlp + ffmpeg."""
    if not shutil.which("yt-dlp") or not shutil.which("ffmpeg"):
        print("[yt_hospital_frames] yt-dlp or ffmpeg missing — skipping.", flush=True)
        return 0

    q_list = queries or YT_SEARCH_QUERIES
    seen_vids: set[str] = set()
    candidates: list[tuple[str, str, int]] = []

    for q in q_list:
        try:
            out = subprocess.check_output(
                ["yt-dlp", "--flat-playlist", "--dump-single-json", f"ytsearch{per_query_videos}:{q}"],
                text=True,
                timeout=30,
                stderr=subprocess.DEVNULL,
            )
            info = json.loads(out)
        except Exception as exc:
            print(f"[yt_hospital_frames] search error for '{q}': {exc}", flush=True)
            continue
        for e in info.get("entries", []) or []:
            vid = str(e.get("id") or "").strip()
            title = str(e.get("title") or "").strip()
            dur = int(e.get("duration") or 0)
            if not vid or vid in seen_vids:
                continue
            if dur < 20 or dur > 1200:
                continue
            t_low = title.lower()
            if any(bw in t_low for bw in YT_BANNED_TITLE_WORDS):
                continue
            seen_vids.add(vid)
            candidates.append((vid, title, dur))

    print(f"[yt_hospital_frames] Found {len(candidates)} candidate public videos; target_frames={target_frames}", flush=True)
    added_total = 0

    with tempfile.TemporaryDirectory(prefix="yt_hosp_") as tmpdir:
        tmp_p = Path(tmpdir)
        for vid, title, dur in candidates:
            if added_total >= target_frames:
                break
            vfile = tmp_p / f"{vid}.mp4"
            fdir = tmp_p / f"frames_{vid}"
            fdir.mkdir(exist_ok=True)
            url = f"https://www.youtube.com/watch?v={vid}"
            try:
                subprocess.run(
                    [
                        "yt-dlp",
                        "--no-playlist",
                        "-f", "bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]/worst[height>=360]",
                        "--max-filesize", "45M",
                        "--socket-timeout", "15",
                        "-o", str(vfile),
                        url,
                    ],
                    check=True,
                    timeout=60,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                continue

            if not vfile.is_file():
                # Handle alternate extension fallback if yt-dlp saved webm/mkv
                matches = list(tmp_p.glob(f"{vid}.*"))
                if not matches:
                    continue
                vfile = matches[0]

            # Skip first 4s (intro titles) and extract 1 frame every `frame_interval_sec`
            start_s = 4 if dur > 25 else 1
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner", "-loglevel", "error",
                        "-ss", str(start_s),
                        "-i", str(vfile),
                        "-vf", f"fps=1/{frame_interval_sec}",
                        "-frames:v", str(max_frames_per_video * 3),
                        "-q:v", "2",
                        str(fdir / "f_%04d.jpg"),
                    ],
                    check=True,
                    timeout=45,
                )
            except Exception:
                vfile.unlink(missing_ok=True)
                continue

            vid_dhashes: list[int] = []
            vid_added = 0
            for idx, fp in enumerate(sorted(fdir.glob("f_*.jpg")), start=1):
                if vid_added >= max_frames_per_video or added_total >= target_frames:
                    break
                rec = writer.try_add_image(
                    raw_bytes=fp.read_bytes(),
                    candidate_id=f"yt_{vid}_f{idx:03d}",
                    source="yt_hospital_frames",
                    group_id=f"yt_{vid}",
                    is_hard_neg_candidate=("empty" in title.lower()),
                    extra_dhash_list=vid_dhashes,
                    extra_dhash_thresh=14,  # Strong intra-video diversity!
                    landscape_only=True,    # Strictly block 9:16 YouTube Shorts with giant subtitles!
                )
                if rec is not None:
                    vid_added += 1
                    added_total += 1

            print(f"  [yt] {vid} ({dur}s) -> +{vid_added} frames (total={added_total}/{target_frames}) | {title[:55]}", flush=True)
            vfile.unlink(missing_ok=True)
            shutil.rmtree(fdir, ignore_errors=True)

    return added_total


def harvest_openverse_flickr(
    writer: CleanPoolWriter,
    target_images: int = 50,
    per_query_pages: int = 3,
) -> int:
    """Harvest modern color CC-licensed wide/square photos from Flickr via Openverse API (0% Wikimedia!)."""
    urls: list[tuple[str, str, bool]] = []
    seen_u: set[str] = set()

    for q, is_hn in OPENVERSE_QUERIES:
        if len(urls) >= target_images * 3:
            break
        for page in range(1, per_query_pages + 1):
            qs = urllib.parse.urlencode(
                {
                    "q": q,
                    "source": "flickr",  # Strictly exclude wikimedia archival scans!
                    "aspect_ratio": "wide,square",
                    "extension": "jpg",
                    "page_size": 20,
                    "page": page,
                }
            )
            api_url = f"https://api.openverse.org/v1/images/?{qs}"
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": "HospitalRobotVisionResearch/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = json.loads(r.read().decode("utf-8"))
            except Exception as exc:
                print(f"[openverse_flickr] query '{q}' p{page} warn: {exc}", flush=True)
                break
            results = data.get("results") or []
            if not results:
                break
            for item in results:
                u = str(item.get("url") or "").strip()
                iid = str(item.get("id") or "")[:16]
                w = int(item.get("width") or 0)
                h = int(item.get("height") or 0)
                if not u or u in seen_u or (w and w < 400) or (h and h < 300):
                    continue
                seen_u.add(u)
                urls.append((iid, u, is_hn))
            time.sleep(0.25)

    print(f"[openverse_flickr] Collected {len(urls)} candidate URLs; downloading target={target_images}", flush=True)

    def _dl(item: tuple[str, str, bool]) -> tuple[str, bytes | None, bool]:
        iid, u, is_hn = item
        time.sleep(0.25)
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "HospitalRobotVisionResearch/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                return iid, r.read(), is_hn
        except Exception:
            return iid, None, is_hn

    added = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_dl, it) for it in urls]
        for fut in as_completed(futs):
            if added >= target_images:
                break
            iid, raw, is_hn = fut.result()
            if not raw:
                continue
            rec = writer.try_add_image(
                raw_bytes=raw,
                candidate_id=f"ov_{iid}",
                source="openverse_flickr",
                group_id=f"ov_{iid}",
                is_hard_neg_candidate=is_hn,
            )
            if rec is not None:
                added += 1

    print(f"[openverse_flickr] Saved {added}/{target_images} modern color images.", flush=True)
    return added


def harvest_openimages_from_hf_checkpoint(
    writer: CleanPoolWriter,
    target_images: int = 50,
    hf_repo: str = "bushle/hospital-real-patient-doctor-v4",
) -> int:
    """Reuse already-fetched clean OpenImages + HF images from our private HF checkpoint (0% Wikimedia!)."""
    from huggingface_hub import hf_hub_url

    tok = (os.environ.get("HF_TOKEN") or "").strip()
    if not tok:
        tp = Path.home() / ".cache" / "huggingface" / "token"
        if tp.is_file():
            tok = tp.read_text(encoding="utf-8").strip()
    if not tok:
        print("[openimages_modern] No HF token available — skipping checkpoint stream.", flush=True)
        return 0

    added = 0
    # Strictly exclude Wikimedia AND old OpenImages hard_negatives (which contained TVs/arcades/airport screens!)
    allowed_dirs = ("openimages_human", "openimages_9m", "hf_simuletic", "hf_malenurse")
    for tar_name in ("staging_checkpoints/pd_clean_stage_a.tar.gz", "staging_checkpoints/pd_clean_stage_a_part2.tar.gz"):
        if added >= target_images:
            break
        url = hf_hub_url(repo_id=hf_repo, repo_type="dataset", filename=tar_name)
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                    for member in tf:
                        if added >= target_images:
                            break
                        if not member.isfile() or not member.name.lower().endswith(".jpg"):
                            continue
                        # Strictly exclude Wikimedia!
                        parts = Path(member.name).parts
                        src_match = next((d for d in allowed_dirs if d in parts), None)
                        if src_match is None:
                            continue
                        f = tf.extractfile(member)
                        if f is None:
                            continue
                        raw = f.read()
                        stem = Path(member.name).stem
                        out_src = "openimages_modern" if "openimages" in src_match else ("hf_modern" if src_match.startswith("hf_") else "hard_negatives")
                        rec = writer.try_add_image(
                            raw_bytes=raw,
                            candidate_id=stem,
                            source=out_src,
                            group_id=stem,
                            is_hard_neg_candidate=(src_match == "hard_negatives"),
                        )
                        if rec is not None:
                            added += 1
        except Exception as exc:
            print(f"[openimages_modern] stream warn on {tar_name}: {exc}", flush=True)

    print(f"[openimages_modern] Reused {added}/{target_images} modern color OpenImages/HF images (0% Wikimedia).", flush=True)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Modern Robot-Aligned Harvester (0% Wikimedia, 100% Modern Color).")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--anchor-hashes", type=Path, default=Path("data/v4_staging_by_class/manifests/anchor_hashes.json"))
    parser.add_argument("--yt-target", type=int, default=60)
    parser.add_argument("--openverse-target", type=int, default=50)
    parser.add_argument("--openimages-target", type=int, default=50)
    parser.add_argument("--max-frames-per-video", type=int, default=10)
    parser.add_argument("--per-query-videos", type=int, default=5)
    parser.add_argument("--openverse-pages", type=int, default=3)
    args = parser.parse_args()

    anchor_shas, anchor_dhashes = _load_anchor_hashes(args.anchor_hashes)
    writer = CleanPoolWriter(args.out_root, anchor_shas=anchor_shas, anchor_dhashes=anchor_dhashes)

    if args.yt_target > 0:
        harvest_youtube_hospital_frames(
            writer,
            target_frames=args.yt_target,
            max_frames_per_video=args.max_frames_per_video,
            per_query_videos=args.per_query_videos,
        )
    if args.openverse_target > 0:
        harvest_openverse_flickr(
            writer,
            target_images=args.openverse_target,
            per_query_pages=args.openverse_pages,
        )
    if args.openimages_target > 0:
        harvest_openimages_from_hf_checkpoint(writer, target_images=args.openimages_target)

    man_dir = args.out_root / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    man_path = man_dir / "pd_modern_candidates.jsonl"
    with man_path.open("w", encoding="utf-8") as f:
        for r in writer.records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n[DONE] Saved {len(writer.records)} modern candidates -> {man_path}")
    print(f"[STATS] {writer.stats}")


if __name__ == "__main__":
    main()
