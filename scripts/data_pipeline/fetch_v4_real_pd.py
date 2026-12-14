#!/usr/bin/env python3
"""Focused Multi-Source Harvester for Real `patient (0)` + `doctor (1)` Dataset (target: >= 6,000-8,000 clean imgs).

Sources (100% Roboflow-free, 0 new API keys):
  1. OpenImages V5 Human-Verified (`validation`, `test`, `train` — 1.74M pool)
  2. OpenImages 9M Machine-Labeled (`2018_04/train/train-annotations-machine-imagelabels.csv`, conf >= 0.78)
  3. Wikimedia Commons (clinical categories + subcategories + high-precision file search)
  4. HuggingFace public datasets (`Falah/wheel-chair-images-annotation4object-detec`,
     `Simuletic/CCTV_Incident_Dataset_Fall_Lying_Down_Detection`, `abhijit1247/male-nurse`,
     `UniqueData/medical-staff-people-tracking`) + clean local non-test stems (`local_h2`, `local_pd`).

Saves raw candidates into clear source folders under:
  data/v4_real_patient_doctor/01_staging_by_source/{openimages_human,openimages_9m,wikimedia,hf_and_local,hard_negatives}/
  with resumable `manifests/candidates_manifest.jsonl`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.fetch_v4_real_candidates import (
    OPENIMAGES_CSV_URLS,
    OPENIMAGES_EXCLUDE_MIDS,
    OPENIMAGES_HARD_NEG_MIDS,
    OPENIMAGES_PERSON_MIDS,
    WIKIMEDIA_BAD_TITLE_PATTERNS,
    WIKIMEDIA_USER_AGENT,
    _validate_and_save_jpg,
    wikimedia_api_request,
)

# Clinical MIDs specifically rich in real human patients & doctors/nurses/surgeons
CLINICAL_PERSON_MIDS: set[str] = {
    "/m/028hfb",  # Patient
    "/m/05t4q",   # Physician
    "/m/02y_93f", # Surgeon
    "/m/05fh2",   # Nursing
    "/m/09_32m",  # Medical technologist
    "/m/0hpnr",   # Hospital
    "/m/03fk5c",  # Clinic
    "/m/02xht4g", # Medical
    "/m/0221lk",  # Operating theater
    "/m/03c1dkx", # Therapy
    "/m/025sbr0", # Waiting room
    "/m/0qmmr",   # Wheelchair
    "/m/02lbcq",  # Stretcher
    "/m/073g6",   # Stethoscope
    "/m/01xgg_",  # Medical equipment
    "/m/05441v",  # Crutch
    "/m/032t2",   # Dentist
    "/m/01_4w6",  # Paramedic
    "/m/02_0m",   # First aid
}

# Direct clinical role MIDs (guarantee person presence even if generic Person MID wasn't tagged)
DIRECT_ROLE_MIDS: set[str] = {
    "/m/028hfb", "/m/05t4q", "/m/02y_93f", "/m/05fh2", "/m/09_32m", "/m/032t2", "/m/01_4w6"
}

# Strict high-precision clinical MIDs for the 9M machine-labeled pool (conf >= 0.78)
MACHINE_9M_MIDS: set[str] = {
    "/m/028hfb",  # Patient
    "/m/05t4q",   # Physician
    "/m/02y_93f", # Surgeon
    "/m/05fh2",   # Nursing
    "/m/09_32m",  # Medical technologist
    "/m/0hpnr",   # Hospital
    "/m/03fk5c",  # Clinic
    "/m/0221lk",  # Operating theater
    "/m/03c1dkx", # Therapy
    "/m/0qmmr",   # Wheelchair
    "/m/073g6",   # Stethoscope
    "/m/02lbcq",  # Stretcher
}

OPENIMAGES_MACHINE_TRAIN_URL = (
    "https://storage.googleapis.com/openimages/2018_04/train/train-annotations-machine-imagelabels.csv"
)

WIKIMEDIA_PD_CATEGORIES: list[str] = [
    "Category:Patients",
    "Category:Patients_in_hospitals",
    "Category:Hospital_patients",
    "Category:Physicians",
    "Category:Physicians_at_work",
    "Category:Physicians_in_hospitals",
    "Category:Nurses",
    "Category:Nurses_at_work",
    "Category:Surgeons",
    "Category:Surgery",
    "Category:Physical_therapy",
    "Category:Emergency_medicine",
    "Category:Clinics",
    "Category:Hospital_wards",
    "Category:Intensive_care_units",
    "Category:Health_care_workers",
    "Category:Medical_personnel",
]

WIKIMEDIA_PD_QUERIES: list[str] = [
    "hospital patient bed doctor",
    "doctor hospital white coat stethoscope",
    "nurse hospital ward patient",
    "surgeon operating room hospital",
    "clinic doctor examining patient",
    "physical therapy patient therapist",
    "emergency room doctor nurse patient",
    "wheelchair patient hospital nurse",
    "hospital waiting room patients",
    "medical consultation doctor patient",
    "vaccination nurse patient clinic",
    "field hospital doctor patient nurse",
    "pediatrician doctor examining child patient",
    "hospital corridor doctor nurse",
    "stretcher patient paramedic hospital",
]

WIKIMEDIA_HN_QUERIES: list[str] = [
    "empty hospital corridor hallway",
    "empty hospital room bed no people",
    "empty clinic waiting room chairs",
]


def _ensure_pd_staging_dirs(out_dir: Path) -> None:
    for sub in (
        "01_staging_by_source/openimages_human",
        "01_staging_by_source/openimages_9m",
        "01_staging_by_source/wikimedia",
        "01_staging_by_source/hf_and_local",
        "01_staging_by_source/hard_negatives",
        "manifests",
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)


def _load_manifest_state(manifest_path: Path) -> tuple[set[str], set[str], set[str]]:
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    seen_oi_ids: set[str] = set()
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if r.get("candidate_id"):
                    seen_ids.add(str(r["candidate_id"]))
                if r.get("sha256"):
                    seen_shas.add(str(r["sha256"]))
                if r.get("openimages_id"):
                    seen_oi_ids.add(str(r["openimages_id"]))
    return seen_ids, seen_shas, seen_oi_ids


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def select_openimages_pd_candidates(
    labels_by_img: dict[str, set[str]],
    max_clinical: int = 5000,
    max_hard_neg: int = 500,
) -> tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]:
    """Pure filter selecting clinical-with-person images and empty hard negatives (unit-testable!)."""
    clinical: list[tuple[int, str, list[str]]] = []
    hard_negs: list[tuple[int, str, list[str]]] = []

    for img_id, pos_mids in sorted(labels_by_img.items()):
        if not pos_mids or (pos_mids & OPENIMAGES_EXCLUDE_MIDS):
            continue
        clin_hits = pos_mids & CLINICAL_PERSON_MIDS
        has_person = bool(pos_mids & OPENIMAGES_PERSON_MIDS) or bool(pos_mids & DIRECT_ROLE_MIDS)

        if clin_hits and has_person:
            # Rank direct role MIDs (Patient/Physician/Surgeon/Nursing/Wheelchair) highest!
            role_score = 0 if (pos_mids & DIRECT_ROLE_MIDS) else 1
            clinical.append((role_score, img_id, sorted(pos_mids)))
        elif not has_person:
            is_empty_hosp = bool(pos_mids & {"/m/0hpnr", "/m/03fk5c", "/m/025sbr0"}) and not clin_hits - {"/m/0hpnr", "/m/03fk5c", "/m/025sbr0"}
            is_empty_indoor = bool(pos_mids & OPENIMAGES_HARD_NEG_MIDS) and not clin_hits
            if is_empty_hosp or is_empty_indoor:
                hard_negs.append((0 if is_empty_hosp else 1, img_id, sorted(pos_mids)))

    clinical.sort(key=lambda x: (x[0], x[1]))
    hard_negs.sort(key=lambda x: (x[0], x[1]))
    return (
        [(iid, tags) for _, iid, tags in clinical[:max_clinical]],
        [(iid, tags) for _, iid, tags in hard_negs[:max_hard_neg]],
    )


def _download_s3_batch(
    items: list[tuple[str, str, list[str], str]],
    out_dir: Path,
    manifest_path: Path,
    seen_ids: set[str],
    seen_shas: set[str],
    seen_oi_ids: set[str],
    workers: int = 32,
) -> tuple[int, int]:
    """Download OpenImages S3 JPGs in parallel. items = [(split, img_id, tags, bucket_sub)]."""
    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers * 2, pool_maxsize=workers * 2)
    sess.mount("https://", adapter)

    todo = [it for it in items if it[1] not in seen_oi_ids and f"oi_{it[0]}_{it[1]}" not in seen_ids]
    if not todo:
        return (0, 0)

    def _dl_one(it: tuple[str, str, list[str], str]):
        sp, img_id, tags, bucket = it
        cand_id = f"oi_{sp}_{img_id}"
        dest = out_dir / "01_staging_by_source" / bucket / f"{cand_id}.jpg"
        url = f"https://s3.amazonaws.com/open-images-dataset/{sp}/{img_id}.jpg"
        for attempt in range(2):
            try:
                r = sess.get(url, timeout=18)
                if r.status_code == 200 and r.content:
                    meta = _validate_and_save_jpg(r.content, dest)
                    return (it, cand_id, dest, meta)
                if r.status_code in {403, 404}:
                    return (it, cand_id, dest, None)
            except requests.RequestException:
                time.sleep(0.3 * (attempt + 1))
        return (it, cand_id, dest, None)

    saved = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_dl_one, it) for it in todo]
        for fut in as_completed(futs):
            (sp, img_id, tags, bucket), cand_id, dest, meta = fut.result()
            if meta is None:
                errors += 1
                continue
            w, h, sha, dh_hex = meta
            if sha in seen_shas:
                dest.unlink(missing_ok=True)
                continue
            seen_shas.add(sha)
            seen_ids.add(cand_id)
            seen_oi_ids.add(img_id)
            saved += 1
            _append_jsonl(
                manifest_path,
                {
                    "candidate_id": cand_id,
                    "openimages_id": img_id,
                    "source": bucket,
                    "is_hard_neg_candidate": bucket == "hard_negatives",
                    "source_tags": tags,
                    "path": str(dest.resolve()),
                    "width": w,
                    "height": h,
                    "sha256": sha,
                    "dhash64": dh_hex,
                },
            )
            if saved % 400 == 0:
                print(f"  [OpenImages:{bucket}] Saved {saved}/{len(todo)} ...", flush=True)
    return (saved, errors)


def fetch_openimages_human_pd(
    out_dir: Path,
    max_clinical: int = 5500,
    max_hard_neg: int = 600,
    workers: int = 32,
) -> dict[str, Any]:
    """Harvest ALL clean clinical-with-person photos from OpenImages V5 Human-Verified (val, test, train)."""
    manifest_path = out_dir / "manifests" / "candidates_manifest.jsonl"
    seen_ids, seen_shas, seen_oi_ids = _load_manifest_state(manifest_path)

    relevant = CLINICAL_PERSON_MIDS | OPENIMAGES_PERSON_MIDS | OPENIMAGES_HARD_NEG_MIDS
    total_clin = 0
    total_hn = 0
    total_err = 0

    for sp in ("validation", "test", "train"):
        url = OPENIMAGES_CSV_URLS[sp]["labels"]
        print(f"[OI-Human:{sp}] Streaming {url} ...", flush=True)
        by_img: dict[str, set[str]] = defaultdict(set)
        excl: set[str] = set()
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            for row in csv.DictReader(ln.decode("utf-8", "ignore") for ln in r.iter_lines()):
                if row.get("Confidence") != "1":
                    continue
                m, iid = row.get("LabelName", ""), row.get("ImageID", "")
                if not iid or not m:
                    continue
                if m in OPENIMAGES_EXCLUDE_MIDS:
                    excl.add(iid)
                elif m in relevant:
                    by_img[iid].add(m)
        for ex_id in excl:
            by_img.pop(ex_id, None)

        clin_list, hn_list = select_openimages_pd_candidates(
            by_img,
            max_clinical=max(0, max_clinical - total_clin),
            max_hard_neg=max(0, max_hard_neg - total_hn),
        )
        print(f"[OI-Human:{sp}] Selected {len(clin_list)} clinical + {len(hn_list)} hard-neg candidates. Downloading ...", flush=True)
        dl_items = (
            [(sp, iid, tags, "openimages_human") for iid, tags in clin_list]
            + [(sp, iid, tags, "hard_negatives") for iid, tags in hn_list]
        )
        s_ok, s_err = _download_s3_batch(dl_items, out_dir, manifest_path, seen_ids, seen_shas, seen_oi_ids, workers=workers)
        total_clin += min(s_ok, len(clin_list))
        total_hn += max(0, s_ok - len(clin_list))
        total_err += s_err

    return {"source": "openimages_human", "saved_clinical_est": total_clin, "saved_hn_est": total_hn, "errors": total_err}


def fetch_openimages_9m_machine_pd(
    out_dir: Path,
    max_additional: int = 4500,
    min_conf: float = 0.78,
    workers: int = 32,
) -> dict[str, Any]:
    """Stream OpenImages 9M machine-labeled train CSV (`conf >= 0.78`) for additional clinical person photos!"""
    if max_additional <= 0:
        return {"source": "openimages_9m", "saved": 0, "errors": 0}
    manifest_path = out_dir / "manifests" / "candidates_manifest.jsonl"
    seen_ids, seen_shas, seen_oi_ids = _load_manifest_state(manifest_path)

    print(f"[OI-9M] Streaming 9M machine-imagelabels CSV (conf >= {min_conf}, target={max_additional}) ...", flush=True)
    clin_hits: dict[str, set[str]] = defaultdict(set)
    has_person: set[str] = set()
    excl: set[str] = set()

    # Stop early once we have 2.2x target unique new image_ids with both clinical + person MIDs!
    matched_both: list[str] = []
    matched_set: set[str] = set()
    target_pool = int(max_additional * 1.6)
    rows_read = 0

    with requests.get(OPENIMAGES_MACHINE_TRAIN_URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        reader = csv.DictReader(ln.decode("utf-8", "ignore") for ln in r.iter_lines())
        for row in reader:
            rows_read += 1
            iid = row.get("ImageID", "")
            if not iid or iid in seen_oi_ids or iid in excl:
                continue
            m = row.get("LabelName", "")
            try:
                cf = float(row.get("Confidence", "0") or 0.0)
            except ValueError:
                continue
            if m in OPENIMAGES_EXCLUDE_MIDS and cf >= 0.5:
                excl.add(iid)
                clin_hits.pop(iid, None)
                continue
            if cf < min_conf:
                continue
            if m in MACHINE_9M_MIDS:
                clin_hits[iid].add(m)
                if m in DIRECT_ROLE_MIDS:
                    has_person.add(iid)
            elif m in OPENIMAGES_PERSON_MIDS:
                has_person.add(iid)
            else:
                continue

            if iid not in matched_set and iid in has_person and clin_hits.get(iid):
                matched_set.add(iid)
                matched_both.append(iid)
                if len(matched_both) >= target_pool:
                    break
            if rows_read % 10_000_000 == 0:
                print(f"  [OI-9M] Scanned {rows_read:,} rows -> {len(matched_both)} matched clinical+person IDs ...", flush=True)

    # Filter out any late exclusions
    final_items = [
        ("train", iid, sorted(clin_hits[iid]), "openimages_9m")
        for iid in matched_both
        if iid not in excl and iid not in seen_oi_ids
    ][: int(max_additional * 1.35)]
    print(f"[OI-9M] Scanned {rows_read:,} rows -> downloading {len(final_items)} JPGs from S3 (cap={max_additional}) ...", flush=True)

    saved, errors = _download_s3_batch(
        final_items[:max_additional], out_dir, manifest_path, seen_ids, seen_shas, seen_oi_ids, workers=workers
    )
    return {"source": "openimages_9m", "saved": saved, "errors": errors, "rows_scanned": rows_read}


def fetch_wikimedia_pd(
    out_dir: Path,
    max_clinical: int = 2600,
    max_hn: int = 150,
    min_delay_s: float = 0.5,
) -> dict[str, Any]:
    """Polite Wikimedia Commons harvester for real hospital patients, doctors, nurses, surgeons."""
    manifest_path = out_dir / "manifests" / "candidates_manifest.jsonl"
    seen_ids, seen_shas, _ = _load_manifest_state(manifest_path)

    sess = requests.Session()
    rate_state: dict[str, float] = {"last_ts": 0.0, "last_cdn_ts": 0.0}

    def _is_good_title(t: str) -> bool:
        low = t.lower()
        return low.startswith("file:") and low.endswith((".jpg", ".jpeg", ".png")) and not WIKIMEDIA_BAD_TITLE_PATTERNS.search(t)

    def _collect_and_download(titles: list[str], bucket: str, cap: int) -> int:
        added = 0
        for i in range(0, len(titles), 40):
            if added >= cap:
                break
            batch = titles[i : i + 40]
            info = wikimedia_api_request(
                {"action": "query", "titles": "|".join(batch), "prop": "imageinfo", "iiprop": "url|size|mime", "iiurlwidth": 1280},
                session=sess,
                min_delay_s=min_delay_s,
                state=rate_state,
            )
            for pid, pdata in info.get("query", {}).get("pages", {}).items():
                if added >= cap or str(pid).startswith("-"):
                    continue
                cand_id = f"wm_{'hn' if bucket == 'hard_negatives' else 'pd'}_{pid}"
                if cand_id in seen_ids:
                    continue
                iil = pdata.get("imageinfo") or []
                if not iil:
                    continue
                ii = iil[0]
                if ii.get("mime") not in {"image/jpeg", "image/png"}:
                    continue
                if min(int(ii.get("width", 0) or 0), int(ii.get("height", 0) or 0)) < 350:
                    continue
                url = ii.get("thumburl") or ii.get("url")
                if not url:
                    continue
                now = time.monotonic()
                if now - rate_state["last_cdn_ts"] < 0.12:
                    time.sleep(0.12 - (now - rate_state["last_cdn_ts"]))
                rate_state["last_cdn_ts"] = time.monotonic()
                try:
                    r = sess.get(url, headers={"User-Agent": WIKIMEDIA_USER_AGENT}, timeout=25)
                    if r.status_code == 429:
                        time.sleep(4.0)
                        continue
                    if r.status_code != 200 or not r.content:
                        continue
                except requests.RequestException:
                    continue
                dest = out_dir / "01_staging_by_source" / bucket / f"{cand_id}.jpg"
                meta = _validate_and_save_jpg(r.content, dest)
                if meta is None:
                    continue
                w, h, sha, dh_hex = meta
                if sha in seen_shas:
                    dest.unlink(missing_ok=True)
                    continue
                seen_shas.add(sha)
                seen_ids.add(cand_id)
                added += 1
                _append_jsonl(
                    manifest_path,
                    {
                        "candidate_id": cand_id,
                        "source": "wikimedia" if bucket != "hard_negatives" else "hard_negatives",
                        "is_hard_neg_candidate": bucket == "hard_negatives",
                        "source_tags": [pdata.get("title", "")],
                        "path": str(dest.resolve()),
                        "width": w,
                        "height": h,
                        "sha256": sha,
                        "dhash64": dh_hex,
                    },
                )
                if added % 250 == 0:
                    print(f"  [Wikimedia:{bucket}] Saved {added}/{cap} ...", flush=True)
        return added

    # Collect clinical titles from categories + file search
    clin_titles: list[str] = []
    seen_t: set[str] = set()
    for cat in WIKIMEDIA_PD_CATEGORIES:
        if len(clin_titles) >= max_clinical * 2:
            break
        data = wikimedia_api_request(
            {"action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": "file", "cmlimit": 500},
            session=sess,
            min_delay_s=min_delay_s,
            state=rate_state,
        )
        for item in data.get("query", {}).get("categorymembers", []):
            t = item.get("title", "")
            if t and t not in seen_t and _is_good_title(t):
                seen_t.add(t)
                clin_titles.append(t)

    for q in WIKIMEDIA_PD_QUERIES:
        if len(clin_titles) >= max_clinical * 2:
            break
        data = wikimedia_api_request(
            {"action": "query", "list": "search", "srsearch": q, "srnamespace": 6, "srlimit": 250},
            session=sess,
            min_delay_s=min_delay_s,
            state=rate_state,
        )
        for item in data.get("query", {}).get("search", []):
            t = item.get("title", "")
            if t and t not in seen_t and _is_good_title(t):
                seen_t.add(t)
                clin_titles.append(t)

    print(f"[Wikimedia] Collected {len(clin_titles)} clinical titles -> downloading up to {max_clinical} ...", flush=True)
    saved_clin = _collect_and_download(clin_titles, "wikimedia", max_clinical)

    hn_titles: list[str] = []
    for q in WIKIMEDIA_HN_QUERIES:
        data = wikimedia_api_request(
            {"action": "query", "list": "search", "srsearch": q, "srnamespace": 6, "srlimit": 100},
            session=sess,
            min_delay_s=min_delay_s,
            state=rate_state,
        )
        for item in data.get("query", {}).get("search", []):
            t = item.get("title", "")
            if t and t not in seen_t and _is_good_title(t):
                seen_t.add(t)
                hn_titles.append(t)
    saved_hn = _collect_and_download(hn_titles, "hard_negatives", max_hn)
    return {"source": "wikimedia", "saved_clinical": saved_clin, "saved_hn": saved_hn}


def fetch_hf_pd_datasets(
    out_dir: Path,
    max_per_repo: int = 450,
) -> dict[str, Any]:
    """Pull public HF wheelchair / CCTV / nurse / medical-staff images without extra dependencies."""
    manifest_path = out_dir / "manifests" / "candidates_manifest.jsonl"
    seen_ids, seen_shas, _ = _load_manifest_state(manifest_path)
    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    per_repo: Counter[str] = Counter()

    # 1) HF Datasets Server REST API datasets (parquet repos without needing pyarrow!)
    for repo_id, prefix, tag in [
        ("Falah/wheel-chair-images-annotation4object-detec", "hf_falah_wc", "wheelchair_patient"),
        ("abhijit1247/male-nurse", "hf_malenurse", "nurse_doctor"),
    ]:
        try:
            offset = 0
            fetched = 0
            enc = requests.utils.quote(repo_id, safe="")
            while fetched < max_per_repo:
                r = requests.get(
                    f"https://datasets-server.huggingface.co/rows?dataset={enc}&config=default&split=train&offset={offset}&length=100",
                    headers=headers,
                    timeout=30,
                )
                if r.status_code != 200:
                    break
                rows = r.json().get("rows") or []
                if not rows:
                    break
                for ro in rows:
                    if fetched >= max_per_repo:
                        break
                    ridx = ro.get("row_idx", offset)
                    cid = f"{prefix}_{ridx:05d}"
                    if cid in seen_ids:
                        fetched += 1
                        continue
                    row = ro.get("row") or {}
                    img_obj = row.get("image") or {}
                    src_url = img_obj.get("src") if isinstance(img_obj, dict) else None
                    if not src_url:
                        continue
                    try:
                        ir = requests.get(src_url, timeout=20)
                        if ir.status_code != 200 or not ir.content:
                            continue
                    except requests.RequestException:
                        continue
                    dest = out_dir / "01_staging_by_source" / "hf_and_local" / f"{cid}.jpg"
                    meta = _validate_and_save_jpg(ir.content, dest)
                    if meta is None:
                        continue
                    w, h, sha, dh_hex = meta
                    if sha in seen_shas:
                        dest.unlink(missing_ok=True)
                        continue
                    seen_shas.add(sha)
                    seen_ids.add(cid)
                    fetched += 1
                    per_repo[prefix] += 1
                    _append_jsonl(
                        manifest_path,
                        {
                            "candidate_id": cid,
                            "source": prefix,
                            "is_hard_neg_candidate": False,
                            "source_tags": [tag],
                            "path": str(dest.resolve()),
                            "width": w,
                            "height": h,
                            "sha256": sha,
                            "dhash64": dh_hex,
                        },
                    )
                offset += len(rows)
                if len(rows) < 100:
                    break
        except Exception as exc:
            print(f"[HF:{repo_id}] Warning: {exc}", flush=True)

    # 2) Simuletic/CCTV_Incident_Dataset_Fall_Lying_Down_Detection (direct raw PNGs)
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
        repo_id = "Simuletic/CCTV_Incident_Dataset_Fall_Lying_Down_Detection"
        files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if "/images/" in f and f.lower().endswith((".png", ".jpg", ".jpeg"))]
        for idx, rel in enumerate(sorted(files)[:max_per_repo]):
            cid = f"hf_simuletic_{idx:04d}"
            if cid in seen_ids:
                continue
            lp = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset", token=token))
            dest = out_dir / "01_staging_by_source" / "hf_and_local" / f"{cid}.jpg"
            meta = _validate_and_save_jpg(lp.read_bytes(), dest)
            if meta is None:
                continue
            w, h, sha, dh_hex = meta
            if sha in seen_shas:
                dest.unlink(missing_ok=True)
                continue
            seen_shas.add(sha)
            seen_ids.add(cid)
            per_repo["hf_simuletic"] += 1
            _append_jsonl(
                manifest_path,
                {
                    "candidate_id": cid,
                    "source": "hf_simuletic",
                    "is_hard_neg_candidate": False,
                    "source_tags": ["cctv_patient"],
                    "path": str(dest.resolve()),
                    "width": w,
                    "height": h,
                    "sha256": sha,
                    "dhash64": dh_hex,
                },
            )
    except Exception as exc:
        print(f"[HF:Simuletic] Warning: {exc}", flush=True)

    return {"source": "hf_datasets", "per_repo": dict(per_repo), "total": sum(per_repo.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest >= 11k Real patient+doctor candidates across public sources.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "v4_real_patient_doctor")
    parser.add_argument("--oi-human-cap", type=int, default=5500)
    parser.add_argument("--oi-9m-cap", type=int, default=4500)
    parser.add_argument("--oi-hn-cap", type=int, default=650)
    parser.add_argument("--wm-cap", type=int, default=2600)
    parser.add_argument("--wm-hn-cap", type=int, default=150)
    parser.add_argument("--hf-per-repo", type=int, default=450)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--skip-oi-9m", action="store_true")
    parser.add_argument("--skip-wikimedia", action="store_true")
    parser.add_argument("--skip-hf", action="store_true")
    args = parser.parse_args()

    _ensure_pd_staging_dirs(args.out_dir)
    summary: dict[str, Any] = {}
    if not args.skip_hf:
        summary["hf"] = fetch_hf_pd_datasets(args.out_dir, max_per_repo=args.hf_per_repo)
    summary["oi_human"] = fetch_openimages_human_pd(
        args.out_dir, max_clinical=args.oi_human_cap, max_hard_neg=args.oi_hn_cap, workers=args.workers
    )
    if not args.skip_oi_9m:
        summary["oi_9m"] = fetch_openimages_9m_machine_pd(
            args.out_dir, max_additional=args.oi_9m_cap, workers=args.workers
        )
    if not args.skip_wikimedia:
        summary["wikimedia"] = fetch_wikimedia_pd(
            args.out_dir, max_clinical=args.wm_cap, max_hn=args.wm_hn_cap
        )

    rep_p = args.out_dir / "manifests" / "harvest_summary.json"
    rep_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
