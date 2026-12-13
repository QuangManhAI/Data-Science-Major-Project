#!/usr/bin/env python3
"""Download Hospital Env dataset, perform leak-free group split on Public data,
and merge both into a single unified 17-class YOLO26 dataset with full audits.

Outputs:
  - data/hospital_env_godot_yolo26/             (downloaded ManhQuangAI/data-vision-robot-godot)
  - models/yolo26n_hospital_robot_v7_boost/     (downloaded v7-Boost weights)
  - data/hospital_merged_yolo26/                (merged train/val/test + audit JSONs)
  - configs/hospital_merged_17class.yaml
  - configs/hospital_merged_pub2x_17class.yaml
  - configs/hospital_merged_eval_real.yaml
  - configs/hospital_merged_eval_sim.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_DIR = REPO_ROOT / "data" / "hospital_doctor_nurse_yolo26"
HOSPITAL_ENV_DIR = REPO_ROOT / "data" / "hospital_env_godot_yolo26"
V7_MODEL_DIR = REPO_ROOT / "models" / "yolo26n_hospital_robot_v7_boost"
MERGED_DIR = REPO_ROOT / "data" / "hospital_merged_yolo26"
MERGED_V2_DIR = REPO_ROOT / "data" / "hospital_merged_yolo26_v2"

HF_HOSPITAL_REPO = "ManhQuangAI/data-vision-robot-godot"

CLASS_NAMES = [
    "patient",
    "doctor",
    "wheelchair",
    "queue_kiosk",
    "reception_counter",
    "sanitizer_stand",
    "pccc_station",
    "medical_waste_bin",
    "water_dispenser",
    "wc_station",
    "elevator_doors",
    "hospital_bed",
    "stretcher_cart",
    "iv_stand",
    "medical_trolley",
    "vital_monitor",
    "hospital_chair",
]


@dataclass(frozen=True)
class SampleRecord:
    source: str
    orig_split: str
    img_path: Path
    lbl_path: Path
    base_stem: str
    group_key: str
    dhash: int
    sha256: str
    class_counts: tuple[tuple[int, int], ...]

    @property
    def has_patient(self) -> bool:
        return any(cid == 0 and cnt > 0 for cid, cnt in self.class_counts)

    @property
    def has_doctor(self) -> bool:
        return any(cid == 1 and cnt > 0 for cid, cnt in self.class_counts)


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(img_path: Path, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) with EXIF orientation applied."""
    with Image.open(img_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.BILINEAR
        )
        px = list(im.get_flattened_data() if hasattr(im, "get_flattened_data") else im.getdata())
    bits = 0
    idx = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            if px[offset + col] > px[offset + col + 1]:
                bits |= 1 << idx
            idx += 1
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Hamming distance between two integer perceptual hashes."""
    return (h1 ^ h2).bit_count()


def extract_base_stem(filename: str) -> str:
    """Strip Roboflow .rf.<hash> suffix to obtain original source image stem."""
    stem = Path(filename).stem
    return stem.split(".rf.")[0]


def extract_group_key(source: str, filename: str) -> str:
    """Derive atomic video/session grouping key so related frames never split."""
    base = extract_base_stem(filename)
    if source == "doctor_v2_filtered_doctor":
        m = re.match(r"^(d\d+)-", base)
        if m:
            return f"{source}:video_{m.group(1)}"
        return f"{source}:base_{base}"

    if source == "patient_doctor_filtered_doctor":
        if "_mp4-" in base:
            vid = base.split("_mp4-")[0]
            return f"{source}:video_{vid}_mp4"
        m = re.match(r"^screenshot-(\d{8})-(\d{4})\d{2}", base)
        if m:
            # Bucket screenshots within the same minute window together.
            return f"{source}:shot_{m.group(1)}_{m.group(2)}"
        return f"{source}:base_{base}"

    if source == "hospital_person_filtered_patient":
        m = re.match(r"^vlcsnap-(\d{4}-\d{2}-\d{2}-\d{2}h\d{2})m", base)
        if m:
            return f"{source}:vlc_{m.group(1)}"
        return f"{source}:base_{base}"

    if source == "giam_sat_benh_vien_filtered_patient":
        m = re.match(r"^(cam_\d+)_", base)
        if m:
            return f"{source}:{m.group(1)}"
        return f"{source}:base_{base}"

    return f"{source}:base_{base}"


def list_hf_tree(repo_id: str, subpath: str = "") -> list[dict]:
    """Recursively list all files in a HuggingFace dataset repository with pagination."""
    files: list[dict] = []
    encoded = urllib.parse.quote(subpath, safe="/")
    url: str | None = f"https://huggingface.co/api/datasets/{repo_id}/tree/main" + (
        f"/{encoded}" if encoded else ""
    )
    while url:
        with urllib.request.urlopen(url, timeout=30) as resp:
            items = json.loads(resp.read().decode("utf-8"))
            link_header = resp.headers.get("Link", "")
        for item in items:
            if item.get("type") == "file":
                files.append(item)
            elif item.get("type") == "directory":
                files.extend(list_hf_tree(repo_id, item["path"]))
        next_url = None
        for part in link_header.split(","):
            if 'rel="next"' in part:
                next_url = part.split(";")[0].strip().strip("<>")
                break
        url = next_url
    return files


def download_hf_files(
    repo_id: str,
    file_items: list[dict],
    dest_mapping: list[tuple[dict, Path]],
    max_workers: int = 10,
) -> tuple[int, int]:
    """Download HuggingFace files using a pooled requests.Session with size-check resume and 429 backoff."""
    import threading
    import requests
    from requests.adapters import HTTPAdapter

    thread_local = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
            sess.mount("https://", adapter)
            sess.headers.update({"User-Agent": "Mozilla/5.0"})
            thread_local.session = sess
        return sess

    def _download_one(pair: tuple[dict, Path]) -> str:
        item, dest_path = pair
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        expected_size = item.get("size")
        if dest_path.exists() and expected_size is not None and dest_path.stat().st_size == expected_size:
            return "skipped"

        rel_path = urllib.parse.quote(item["path"], safe="/")
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_path}"
        sess = _get_session()
        for attempt in range(8):
            try:
                resp = sess.get(url, timeout=60)
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else min(30.0, 2.0 * (1.5**attempt))
                    )
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                dest_path.write_bytes(resp.content)
                return "downloaded"
            except Exception as e:
                if attempt == 7:
                    raise RuntimeError(f"Failed downloading {item['path']}: {e}") from e
                time.sleep(min(20.0, 1.5 * (1.5**attempt)))
        return "downloaded"

    downloaded = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_one, pair) for pair in dest_mapping]
        done = 0
        total = len(futures)
        for fut in as_completed(futures):
            status = fut.result()
            if status == "downloaded":
                downloaded += 1
            else:
                skipped += 1
            done += 1
            if done % 500 == 0 or done == total:
                print(f"  [HF Download] {done}/{total} (downloaded={downloaded}, skipped={skipped})", flush=True)
    return downloaded, skipped


def download_hospital_env_and_v7(skip_download: bool = False) -> None:
    """Download ManhQuangAI/data-vision-robot-godot and v7-Boost model weights."""
    if skip_download:
        print("⏭️  Skipping download (--skip-download set).")
        return

    hf_cache = HOSPITAL_ENV_DIR / ".cache"
    if hf_cache.exists():
        shutil.rmtree(hf_cache)

    print(f"📥 Listing files from HuggingFace dataset: {HF_HOSPITAL_REPO} ...")
    all_items = list_hf_tree(HF_HOSPITAL_REPO, "")
    print(f"   Found {len(all_items)} files in {HF_HOSPITAL_REPO}")

    dest_pairs: list[tuple[dict, Path]] = []
    for item in all_items:
        p = item["path"]
        if p.endswith(".cache"):
            continue
        if p.startswith("model/"):
            rel = p[len("model/") :]
            dest_pairs.append((item, V7_MODEL_DIR / rel))
        else:
            dest_pairs.append((item, HOSPITAL_ENV_DIR / p))

    downloaded, skipped = download_hf_files(HF_HOSPITAL_REPO, all_items, dest_pairs, max_workers=10)
    print(f"✅ Hospital Env + v7-Boost download ready (downloaded={downloaded}, skipped={skipped})")


def parse_yolo_labels(lbl_path: Path) -> Counter[int]:
    """Count class occurrences inside a YOLO .txt label file."""
    counts: Counter[int] = Counter()
    if not lbl_path.exists():
        return counts
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                counts[int(parts[0])] += 1
    return counts


def build_atomic_clusters(samples: list[SampleRecord], dhash_threshold: int = 8) -> list[list[SampleRecord]]:
    """Cluster samples via Union-Find on base_stem, group_key, SHA-256, and dHash <= threshold."""
    n = len(samples)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_group: dict[str, int] = {}
    by_base: dict[str, int] = {}
    by_sha: dict[str, int] = {}
    for i, s in enumerate(samples):
        if s.group_key in by_group:
            union(i, by_group[s.group_key])
        else:
            by_group[s.group_key] = i

        if s.base_stem in by_base:
            union(i, by_base[s.base_stem])
        else:
            by_base[s.base_stem] = i

        if s.sha256 in by_sha:
            union(i, by_sha[s.sha256])
        else:
            by_sha[s.sha256] = i

    # Cross-sample perceptual similarity check within the public dataset
    for i in range(n):
        hi = samples[i].dhash
        for j in range(i + 1, n):
            if find(i) != find(j) and hamming_distance(hi, samples[j].dhash) <= dhash_threshold:
                union(i, j)

    clusters_map: dict[int, list[SampleRecord]] = defaultdict(list)
    for i, s in enumerate(samples):
        clusters_map[find(i)].append(s)

    return [sorted(v, key=lambda x: str(x.img_path)) for v in clusters_map.values()]


def select_diverse_keyframes(items: list[SampleRecord], max_k: int) -> list[SampleRecord]:
    """Greedily pick up to max_k visually diverse samples maximizing min dHash distance."""
    if len(items) <= max_k:
        return list(items)
    # Start from the sample with highest total box count (deterministic tie-break by filename)
    ordered = sorted(items, key=lambda s: (-sum(c for _, c in s.class_counts), s.img_path.name))
    chosen = [ordered[0]]
    remaining = ordered[1:]
    while len(chosen) < max_k and remaining:
        best_idx = max(
            range(len(remaining)),
            key=lambda idx: min(hamming_distance(remaining[idx].dhash, c.dhash) for c in chosen),
        )
        chosen.append(remaining.pop(best_idx))
    return chosen


def _collect_source_samples(
    public_dir: Path, folders: Iterable[str]
) -> dict[str, list[SampleRecord]]:
    """Collect image/label metadata records for the specified public dataset folders."""
    by_folder: dict[str, list[SampleRecord]] = defaultdict(list)
    for folder in folders:
        fpath = public_dir / folder
        for orig_split in ["train", "valid", "test"]:
            idir = fpath / orig_split / "images"
            ldir = fpath / orig_split / "labels"
            if not idir.is_dir():
                continue
            for img_p in sorted(idir.iterdir()):
                if img_p.name.startswith(".") or img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                lbl_p = ldir / f"{img_p.stem}.txt"
                cls_cnt = parse_yolo_labels(lbl_p)
                by_folder[folder].append(
                    SampleRecord(
                        source=folder,
                        orig_split=orig_split,
                        img_path=img_p,
                        lbl_path=lbl_p,
                        base_stem=extract_base_stem(img_p.name),
                        group_key=extract_group_key(folder, img_p.name),
                        dhash=compute_dhash(img_p),
                        sha256=compute_sha256(img_p),
                        class_counts=tuple(sorted(cls_cnt.items())),
                    )
                )
    return by_folder


def _split_hospital_person_clusters(
    hp_samples: list[SampleRecord],
    v1_pub_dhashes: list[int],
    sim_dhashes: list[int] | None,
    seed: int,
    val_ratio: float = 0.15,
    test_ratio: float = 0.11,
) -> dict[str, list[SampleRecord]]:
    """Split hospital_person_filtered_patient clusters cleanly without leaking to v1 or across splits."""
    hp_out: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test_patient_cctv": []}
    if not hp_samples:
        return hp_out

    hp_clusters = sorted(
        build_atomic_clusters(hp_samples, dhash_threshold=8),
        key=lambda cl: (-len(cl), str(cl[0].img_path)),
    )
    max_eval_cluster_size = max(20, int(len(hp_samples) * 0.25))
    eligible: list[list[SampleRecord]] = []

    for cl in hp_clusters:
        # Mega corridor cluster or any cluster within dHash thresholds of existing v1/sim stays in train.
        touches_v1_pub = any(
            hamming_distance(s.dhash, d) <= 8 for s in cl for d in v1_pub_dhashes
        )
        touches_sim = bool(sim_dhashes) and any(
            hamming_distance(s.dhash, d) <= 4 for s in cl for d in sim_dhashes
        )
        if len(cl) > max_eval_cluster_size or touches_v1_pub or touches_sim:
            hp_out["train"].extend(cl)
        else:
            eligible.append(cl)

    hp_rng = random.Random(seed + 101)
    hp_rng.shuffle(eligible)

    target_test = max(18, round(len(hp_samples) * test_ratio))
    target_val = max(24, round(len(hp_samples) * val_ratio))

    test_count = 0
    val_count = 0
    for cl in eligible:
        if test_count < target_test and len(cl) <= 18:
            keyframes = select_diverse_keyframes(cl, max_k=10)
            hp_out["test_patient_cctv"].extend(keyframes)
            test_count += len(keyframes)
        elif val_count < target_val and len(cl) <= 18:
            keyframes = select_diverse_keyframes(cl, max_k=10)
            hp_out["val"].extend(keyframes)
            val_count += len(keyframes)
        else:
            hp_out["train"].extend(cl)

    return hp_out


def split_public_samples(
    public_dir: Path,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    doctor_v2_max_per_video: int = 15,
    include_hospital_person: bool = False,
    sim_dhashes: list[int] | None = None,
) -> dict[str, list[SampleRecord]]:
    """Split public datasets cleanly by atomic cluster with zero video/augmentation leakage.

    Rules:
      - hospital2_filtered_doctor_nurse + patient_doctor_filtered_doctor:
        Stratified group split 70/15/15 by (source, class_profile).
        In val/test: keep strictly 1 clean image per base_stem, and cap multi-base video
        clusters to at most 2 maximally diverse frames.
        In train: keep existing Roboflow augmented variants belonging to train clusters.
      - doctor_v2_filtered_doctor:
        Subsample up to `doctor_v2_max_per_video` diverse keyframes per video cluster;
        assign video `d2` to val, all other videos (`d1`, `d4`, `d5`) to train, 0 to test.
      - hospital_person_filtered_patient (when include_hospital_person=True):
        Cluster by VLC minute window + dHash <= 8, isolate mega/colliding clusters to train,
        and split remaining disjoint clusters into train / val / test_patient_cctv.
    """
    rng = random.Random(seed)
    target_folders = [
        "hospital2_filtered_doctor_nurse",
        "patient_doctor_filtered_doctor",
        "doctor_v2_filtered_doctor",
    ]
    if include_hospital_person:
        target_folders.append("hospital_person_filtered_patient")

    collected = _collect_source_samples(public_dir, target_folders)
    multi_cls_samples = (
        collected["hospital2_filtered_doctor_nurse"] + collected["patient_doctor_filtered_doctor"]
    )
    doctor_v2_samples = collected["doctor_v2_filtered_doctor"]
    hospital_person_samples = collected.get("hospital_person_filtered_patient", [])

    clusters = build_atomic_clusters(multi_cls_samples, dhash_threshold=8)
    # Stratify clusters by (dominant_source, has_patient, has_doctor)
    strata: dict[tuple[str, bool, bool], list[list[SampleRecord]]] = defaultdict(list)
    for cl in clusters:
        src = Counter(s.source for s in cl).most_common(1)[0][0]
        has_p = any(s.has_patient for s in cl)
        has_d = any(s.has_doctor for s in cl)
        strata[(src, has_p, has_d)].append(cl)

    split_clusters: dict[str, list[list[SampleRecord]]] = {"train": [], "val": [], "test": []}
    for key in sorted(strata.keys()):
        group_list = strata[key]
        rng.shuffle(group_list)
        n = len(group_list)
        if n >= 3:
            n_test = max(1, round(n * test_ratio))
            n_val = max(1, round(n * val_ratio))
            if n_test + n_val >= n:
                n_test = 1
                n_val = 1
        elif n == 2:
            n_test, n_val = 0, 1
        else:
            n_test, n_val = 0, 0

        split_clusters["test"].extend(group_list[:n_test])
        split_clusters["val"].extend(group_list[n_test : n_test + n_val])
        split_clusters["train"].extend(group_list[n_test + n_val :])

    assigned: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}
    for cl in split_clusters["train"]:
        # For very large video clusters in train (e.g., -_mp4 with 25 frames), keep max 12 diverse frames
        if len({s.base_stem for s in cl}) > 6:
            # Keep 1 image per base first, then sample diverse keyframes
            by_base: dict[str, list[SampleRecord]] = defaultdict(list)
            for s in cl:
                by_base[s.base_stem].append(s)
            reps = [v[0] for v in by_base.values()]
            chosen_reps = select_diverse_keyframes(reps, max_k=12)
            chosen_bases = {r.base_stem for r in chosen_reps}
            assigned["train"].extend([s for s in cl if s.base_stem in chosen_bases])
        else:
            assigned["train"].extend(cl)

    for ev_split in ["val", "test"]:
        for cl in split_clusters[ev_split]:
            # Strictly 1 clean image per base_stem (drop Roboflow augmentations)
            by_base = {}
            for s in cl:
                if s.base_stem not in by_base:
                    by_base[s.base_stem] = s
            reps = list(by_base.values())
            # Cap multi-frame video/session clusters in val/test at 2 diverse frames
            assigned[ev_split].extend(select_diverse_keyframes(reps, max_k=2))

    # Handle doctor_v2_filtered_doctor: subsample diverse keyframes per video clip,
    # put video d2 into val, and d1/d4/d5 into train; exclude from test.
    doc_v2_by_group: dict[str, list[SampleRecord]] = defaultdict(list)
    for s in doctor_v2_samples:
        doc_v2_by_group[s.group_key].append(s)
    for gkey, items in sorted(doc_v2_by_group.items()):
        keyframes = select_diverse_keyframes(items, max_k=doctor_v2_max_per_video)
        if gkey.endswith("video_d2"):
            assigned["val"].extend(keyframes)
        else:
            assigned["train"].extend(keyframes)

    if include_hospital_person:
        v1_pub_dhashes = [s.dhash for sp in ("train", "val", "test") for s in assigned[sp]]
        hp_splits = _split_hospital_person_clusters(
            hospital_person_samples,
            v1_pub_dhashes=v1_pub_dhashes,
            sim_dhashes=sim_dhashes,
            seed=seed,
        )
        assigned["train"].extend(hp_splits["train"])
        assigned["val"].extend(hp_splits["val"])
        assigned["test_patient_cctv"] = hp_splits["test_patient_cctv"]

    return assigned


def collect_giam_sat_external_samples(public_dir: Path) -> list[SampleRecord]:
    """Collect giam_sat_benh_vien_filtered_patient for external 1-class stress eval only (never train/val)."""
    return _collect_source_samples(public_dir, ["giam_sat_benh_vien_filtered_patient"]).get(
        "giam_sat_benh_vien_filtered_patient", []
    )


def _clean_and_copy_pair(
    src_img: Path,
    src_lbl: Path,
    dst_img: Path,
    dst_lbl: Path,
    valid_classes: set[int] | None = None,
) -> tuple[Counter[int], list[str]]:
    """Copy image (converting non-JPG or re-saving EXIF-clean if needed) and validate YOLO labels."""
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)

    if src_img.suffix.lower() in {".jpg", ".jpeg"}:
        shutil.copy2(src_img, dst_img)
    else:
        with Image.open(src_img) as im:
            ImageOps.exif_transpose(im).convert("RGB").save(dst_img, format="JPEG", quality=95)

    counts: Counter[int] = Counter()
    issues: list[str] = []
    clean_lines: list[str] = []

    if src_lbl.exists():
        with open(src_lbl, "r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, 1):
                parts = raw.strip().split()
                if not parts:
                    continue
                if len(parts) < 5:
                    issues.append(f"{src_lbl.name}:L{line_no} malformed line")
                    continue
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
                if valid_classes is not None and cid not in valid_classes:
                    issues.append(f"{src_lbl.name}:L{line_no} invalid class {cid}")
                    continue
                # Clamp tiny float precision boundary drift to [0, 1]
                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                w = min(max(w, 1e-6), 1.0)
                h = min(max(h, 1e-6), 1.0)
                clean_lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                counts[cid] += 1

    with open(dst_lbl, "w", encoding="utf-8") as f:
        if clean_lines:
            f.write("\n".join(clean_lines) + "\n")

    return counts, issues


def write_yaml_configs(merged_dir: Path, version: str = "v1") -> None:
    """Write the dataset YAML config files pointing to the local merged dataset."""
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
    prefix = "hospital_merged_v2" if version == "v2" else "hospital_merged"

    def _write(path: Path, body: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")

    resolved = merged_dir.resolve()
    try:
        base_path = resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        base_path = str(resolved)
    _write(
        REPO_ROOT / "configs" / f"{prefix}_17class.yaml",
        f"path: {base_path}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnc: 17\nnames:\n{names_block}\n",
    )
    _write(
        REPO_ROOT / "configs" / f"{prefix}_pub2x_17class.yaml",
        f"path: {base_path}\ntrain: lists/train_pub2x.txt\nval: val/images\ntest: test/images\n\nnc: 17\nnames:\n{names_block}\n",
    )
    _write(
        REPO_ROOT / "configs" / f"{prefix}_eval_real.yaml",
        f"path: {base_path}\ntrain: lists/train_real.txt\nval: lists/val_real.txt\ntest: lists/test_real.txt\n\nnc: 17\nnames:\n{names_block}\n",
    )
    _write(
        REPO_ROOT / "configs" / f"{prefix}_eval_sim.yaml",
        f"path: {base_path}\ntrain: lists/train_sim.txt\nval: lists/val_sim.txt\ntest: lists/test_sim.txt\n\nnc: 17\nnames:\n{names_block}\n",
    )
    if version == "v2":
        _write(
            REPO_ROOT / "configs" / "hospital_merged_v2_eval_real_2cls.yaml",
            f"path: {base_path}\ntrain: lists/train_real.txt\nval: lists/val_real_2cls.txt\ntest: lists/test_real.txt\n\nnc: 17\nnames:\n{names_block}\n",
        )
        _write(
            REPO_ROOT / "configs" / "hospital_merged_v2_eval_real_patient.yaml",
            f"path: {base_path}\ntrain: lists/train_real.txt\nval: lists/val_real_patient.txt\ntest: lists/test_patient_cctv.txt\n\nnc: 17\nnames:\n{names_block}\n",
        )
        _write(
            REPO_ROOT / "configs" / "hospital_merged_v2_eval_patient_cctv.yaml",
            f"path: {base_path}\ntrain: lists/train_real.txt\nval: test_patient_cctv/images\ntest: test_patient_cctv/images\n\nnc: 17\nnames:\n{names_block}\n",
        )
        _write(
            REPO_ROOT / "configs" / "hospital_merged_v2_eval_cctv_external.yaml",
            f"path: {base_path}\ntrain: lists/train_real.txt\nval: test_cctv_person_external/images\ntest: test_cctv_person_external/images\n\nnc: 17\nnames:\n{names_block}\n",
        )


def audit_merged_dataset(
    merged_dir: Path,
    dhash_threshold: int = 8,
    extra_eval_splits: tuple[str, ...] = (),
) -> dict:
    """Verify 0 SHA-256 overlap, 0 dHash<=threshold cross-split leakage, and valid labels."""
    split_hashes: dict[str, dict[str, str]] = {}
    split_dhashes: dict[str, list[tuple[str, int]]] = {}
    split_stats: dict[str, dict] = {}
    bbox_issues: list[str] = []
    all_splits = ["train", "val", "test", *extra_eval_splits]

    for split in all_splits:
        idir = merged_dir / split / "images"
        ldir = merged_dir / split / "labels"
        imgs = sorted([p for p in idir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        lbls = sorted(ldir.glob("*.txt"))
        assert {p.stem for p in imgs} == {p.stem for p in lbls}, f"Image/label mismatch in {split}"

        hashes: dict[str, str] = {}
        dhashes: list[tuple[str, int]] = []
        sim_cls = Counter()
        pub_cls = Counter()
        sim_imgs = 0
        pub_imgs = 0

        for img_p in imgs:
            h = compute_sha256(img_p)
            dh = compute_dhash(img_p)
            hashes[h] = img_p.name
            dhashes.append((img_p.name, dh))

            is_pub = img_p.name.startswith("pub_")
            if is_pub:
                pub_imgs += 1
            else:
                sim_imgs += 1

            lbl_p = ldir / f"{img_p.stem}.txt"
            with open(lbl_p, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cid = int(parts[0])
                    xc, yc, w, h_box = map(float, parts[1:5])
                    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h_box <= 1.0):
                        bbox_issues.append(f"{split}/{lbl_p.name}: {parts}")
                    if is_pub:
                        pub_cls[cid] += 1
                    else:
                        sim_cls[cid] += 1

        split_hashes[split] = hashes
        split_dhashes[split] = dhashes
        split_stats[split] = {
            "total_images": len(imgs),
            "sim_images": sim_imgs,
            "pub_images": pub_imgs,
            "total_boxes": sum(sim_cls.values()) + sum(pub_cls.values()),
            "sim_boxes": sum(sim_cls.values()),
            "pub_boxes": sum(pub_cls.values()),
            "sim_class_counts": {CLASS_NAMES[k]: v for k, v in sorted(sim_cls.items())},
            "pub_class_counts": {CLASS_NAMES[k]: v for k, v in sorted(pub_cls.items())},
        }

    sha_overlaps: dict[str, int] = {}
    split_pairs = [
        (all_splits[i], all_splits[j])
        for i in range(len(all_splits))
        for j in range(i + 1, len(all_splits))
    ]
    for sp_a, sp_b in split_pairs:
        sha_overlaps[f"{sp_a}_{sp_b}"] = len(set(split_hashes[sp_a]) & set(split_hashes[sp_b]))

    # Cross-split dHash check between public images vs all splits, and eval pub vs sim
    dhash_leaks: list[dict] = []
    pub_by_split = {
        sp: [(n, dh) for n, dh in split_dhashes[sp] if n.startswith("pub_")]
        for sp in all_splits
    }
    for sp_a, sp_b in split_pairs:
        for na, dha in pub_by_split[sp_a]:
            for nb, dhb in pub_by_split[sp_b]:
                dist = hamming_distance(dha, dhb)
                if dist <= dhash_threshold:
                    dhash_leaks.append({"split_a": sp_a, "img_a": na, "split_b": sp_b, "img_b": nb, "dist": dist})

    sim_all = [(sp, n, dh) for sp in all_splits for n, dh in split_dhashes[sp] if n.startswith("sim_")]
    pub_all = [(sp, n, dh) for sp in all_splits for n, dh in split_dhashes[sp] if n.startswith("pub_")]
    for sp_p, np_name, dhp in pub_all:
        if sp_p == "train":
            continue
        for sp_s, ns_name, dhs in sim_all:
            dist = hamming_distance(dhp, dhs)
            if dist <= 4:
                dhash_leaks.append({"split_a": sp_p, "img_a": np_name, "split_b": sp_s, "img_b": ns_name, "dist": dist})

    report = {
        "splits": split_stats,
        "sha256_overlaps": sha_overlaps,
        "cross_split_dhash_leaks": dhash_leaks,
        "bbox_issues": bbox_issues,
        "audit_passed": (
            all(v == 0 for v in sha_overlaps.values())
            and len(dhash_leaks) == 0
            and len(bbox_issues) == 0
        ),
    }
    return report


def _verify_frozen_test_v1(target_dir: Path) -> bool:
    """Copy Test_V1_Frozen verbatim from v1 and verify SHA-256 parity with v1 manifest."""
    manifest_path = MERGED_DIR / "test_manifest_sha256.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 frozen test manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    src_test = MERGED_DIR / "test"
    dst_test = target_dir / "test"
    shutil.copytree(src_test, dst_test)

    actual_imgs = {p.name: p for p in (dst_test / "images").glob("*.jpg")}
    if set(actual_imgs.keys()) != set(manifest.keys()):
        raise RuntimeError("Frozen Test_V1 image set mismatch!")
    for name, expected in manifest.items():
        img_p = actual_imgs[name]
        lbl_p = dst_test / "labels" / f"{img_p.stem}.txt"
        if compute_sha256(img_p) != expected["image_sha256"] or compute_sha256(lbl_p) != expected["label_sha256"]:
            raise RuntimeError(f"Test_V1_Frozen checksum mismatch for {name}")
    return True


def build_merged_dataset(skip_download: bool = False, seed: int = 42, version: str = "v1") -> dict:
    """Execute full download, group-split, merge, YAML export, and leakage audit."""
    download_hospital_env_and_v7(skip_download=skip_download)
    target_dir = MERGED_V2_DIR if version == "v2" else MERGED_DIR

    if target_dir.exists():
        print(f"🧹 Removing existing merged directory: {target_dir}")
        shutil.rmtree(target_dir)

    build_splits = ["train", "val"] if version == "v2" else ["train", "val", "test"]
    for sp in build_splits:
        (target_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (target_dir / sp / "labels").mkdir(parents=True, exist_ok=True)
    if version == "v2":
        for sp in ["test_patient_cctv", "test_cctv_person_external"]:
            (target_dir / sp / "images").mkdir(parents=True, exist_ok=True)
            (target_dir / sp / "labels").mkdir(parents=True, exist_ok=True)
    (target_dir / "lists").mkdir(parents=True, exist_ok=True)

    sim_dhashes: list[int] | None = None
    if version == "v2":
        print("🔒 Freezing Test_V1_Frozen verbatim from Phase 1 dataset...")
        _verify_frozen_test_v1(target_dir)
        sim_dhashes = [
            compute_dhash(p)
            for sp in ["train", "val", "test"]
            for p in sorted((HOSPITAL_ENV_DIR / sp / "images").iterdir())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

    print(f"🔍 Splitting Public dataset ({version}) by atomic cluster...")
    pub_splits = split_public_samples(
        PUBLIC_DIR,
        seed=seed,
        include_hospital_person=(version == "v2"),
        sim_dhashes=sim_dhashes,
    )
    for sp, items in pub_splits.items():
        print(f"   Public {sp:<18}: {len(items)} images")

    short_src = {
        "hospital2_filtered_doctor_nurse": "h2",
        "patient_doctor_filtered_doctor": "pd",
        "doctor_v2_filtered_doctor": "dv2",
        "hospital_person_filtered_patient": "hp",
        "giam_sat_benh_vien_filtered_patient": "gs",
    }

    lists_map: dict[str, list[str]] = defaultdict(list)
    all_issues: list[str] = []

    # 1. Copy Hospital Env splits (sim_*)
    print("🏥 Copying Hospital Env (ManhQuangAI/data-vision-robot-godot) into merged splits...")
    for sp in build_splits:
        src_idir = HOSPITAL_ENV_DIR / sp / "images"
        src_ldir = HOSPITAL_ENV_DIR / sp / "labels"
        imgs = sorted([p for p in src_idir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        for img_p in imgs:
            lbl_p = src_ldir / f"{img_p.stem}.txt"
            out_stem = f"sim_{sp}_{img_p.stem}"
            dst_img = target_dir / sp / "images" / f"{out_stem}.jpg"
            dst_lbl = target_dir / sp / "labels" / f"{out_stem}.txt"
            _, issues = _clean_and_copy_pair(img_p, lbl_p, dst_img, dst_lbl, valid_classes=set(range(17)))
            all_issues.extend(issues)
            abs_p = str(dst_img.resolve())
            lists_map[f"{sp}_sim"].append(abs_p)
            lists_map[f"{sp}_1x"].append(abs_p)
            if sp == "train":
                lists_map["train_pub2x"].append(abs_p)

    # 2. Copy Public splits (pub_*)
    print("🌐 Copying leak-free Public splits into merged splits...")
    pub_target_splits = ["train", "val", "test_patient_cctv"] if version == "v2" else ["train", "val", "test"]
    for sp in pub_target_splits:
        for rec in pub_splits.get(sp, []):
            prefix = short_src[rec.source]
            out_stem = f"pub_{prefix}_{rec.orig_split}_{rec.img_path.stem}"
            dst_img = target_dir / sp / "images" / f"{out_stem}.jpg"
            dst_lbl = target_dir / sp / "labels" / f"{out_stem}.txt"
            valid_cls = {0} if rec.source == "hospital_person_filtered_patient" else {0, 1}
            _, issues = _clean_and_copy_pair(rec.img_path, rec.lbl_path, dst_img, dst_lbl, valid_classes=valid_cls)
            all_issues.extend(issues)
            abs_p = str(dst_img.resolve())
            if sp == "test_patient_cctv":
                lists_map["test_patient_cctv"].append(abs_p)
            else:
                lists_map[f"{sp}_real"].append(abs_p)
                lists_map[f"{sp}_1x"].append(abs_p)
                if version == "v2" and sp == "val":
                    if rec.source == "hospital_person_filtered_patient":
                        lists_map["val_real_patient"].append(abs_p)
                    else:
                        lists_map["val_real_2cls"].append(abs_p)
                if sp == "train":
                    lists_map["train_pub2x"].extend([abs_p, abs_p])

    if version == "v2":
        # Populate test_* lists pointing to Test_V1_Frozen inside target_dir
        for p in sorted((target_dir / "test" / "images").glob("*.jpg")):
            abs_p = str(p.resolve())
            lists_map["test_1x"].append(abs_p)
            if p.name.startswith("pub_"):
                lists_map["test_real"].append(abs_p)
            else:
                lists_map["test_sim"].append(abs_p)

        # Copy giam_sat_benh_vien_filtered_patient ONLY as isolated external 1-class stress test
        ext_samples = collect_giam_sat_external_samples(PUBLIC_DIR)
        print(f"🧪 Copying {len(ext_samples)} giam_sat external CCTV frames ONLY to test_cctv_person_external/...")
        for rec in ext_samples:
            out_stem = f"pub_gs_{rec.orig_split}_{rec.img_path.stem}"
            dst_img = target_dir / "test_cctv_person_external" / "images" / f"{out_stem}.jpg"
            dst_lbl = target_dir / "test_cctv_person_external" / "labels" / f"{out_stem}.txt"
            _, issues = _clean_and_copy_pair(rec.img_path, rec.lbl_path, dst_img, dst_lbl, valid_classes={0})
            all_issues.extend(issues)
            lists_map["test_cctv_person_external"].append(str(dst_img.resolve()))

    # Write path lists
    for name, paths in lists_map.items():
        (target_dir / "lists" / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")

    write_yaml_configs(target_dir, version=version)

    print("🔒 Running SHA-256 + dHash + Bbox Integrity Audit...")
    extra_splits = ("test_patient_cctv", "test_cctv_person_external") if version == "v2" else ()
    audit = audit_merged_dataset(target_dir, dhash_threshold=8, extra_eval_splits=extra_splits)
    audit["version"] = version
    audit["copy_issues"] = all_issues
    if version == "v2":
        audit["test_v1_frozen_verified"] = True
        audit["excluded_from_train_val"] = ["giam_sat_benh_vien_filtered_patient (white-coat doctors mislabeled as patient + 4/4 cam leak)"]
    audit["audit_passed"] = audit["audit_passed"] and (len(all_issues) == 0)

    (target_dir / "dataset_audit_report.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Freeze Test manifest SHA-256
    test_manifest = {}
    for p in sorted((target_dir / "test" / "images").glob("*.jpg")):
        lbl = target_dir / "test" / "labels" / f"{p.stem}.txt"
        test_manifest[p.name] = {
            "image_sha256": compute_sha256(p),
            "label_sha256": compute_sha256(lbl),
        }
    (target_dir / "test_manifest_sha256.json").write_text(
        json.dumps(test_manifest, indent=2), encoding="utf-8"
    )

    print(f"\n================ MERGED DATASET SUMMARY ({version}) ================")
    for sp in ["train", "val", "test", *extra_splits]:
        st = audit["splits"][sp]
        print(
            f"  {sp:<25}: {st['total_images']:4d} imgs "
            f"(sim={st['sim_images']}, pub={st['pub_images']}) | "
            f"boxes={st['total_boxes']} (sim={st['sim_boxes']}, pub={st['pub_boxes']})"
        )
    print(f"  SHA-256 overlaps: {audit['sha256_overlaps']}")
    print(f"  Cross-split dHash leaks: {len(audit['cross_split_dhash_leaks'])}")
    print(f"  Audit passed: {audit['audit_passed']}")
    print("========================================================")

    if not audit["audit_passed"]:
        raise RuntimeError(f"Dataset audit failed! Check {target_dir / 'dataset_audit_report.json'}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free merged Hospital Env + Public YOLO26 dataset")
    parser.add_argument("--skip-download", action="store_true", help="Skip HuggingFace download step")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified group split")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1", help="Dataset version to build")
    args = parser.parse_args()
    build_merged_dataset(skip_download=args.skip_download, seed=args.seed, version=args.version)


if __name__ == "__main__":
    main()
