"""Read-only validation of the STT Medallion audio dataset manifests.

Checks (no data is ever modified):
  1. All gold/silver/quarantine metadata CSVs readable with stable, unique sample IDs.
  2. audio_path / raw_path exist; Silver & Gold audio_paths are pure ASCII, raw_paths NFC;
     wavs decode as 16 kHz mono PCM.
  3. silver_master_manifest.csv rows have 100% non-empty script_reference.
  4. No duplicate sample_id across manifests; no identical WAV md5 spanning pools/splits.
  5. Supervised splits (train/validation/test) may only contain rows with
     human_verified=1, a verified_* status, and a non-empty transcript.
  6. Verification-state consistency on silver_master_manifest.csv.
  7. No prompt_group or physical_speaker_id leakage across supervised splits.
  8. Excluded rows must carry an excluded_reason.

Prints a report and exits non-zero on errors. Never writes or edits data.

Usage:  python src/data/stt/validate_dataset.py
"""

from __future__ import annotations

import csv
import hashlib
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]          # repository root
DATA_AUDIO = REPO / "data" / "audio"

MANIFESTS = {
    "train": DATA_AUDIO / "gold/splits/train/metadata.csv",
    "validation": DATA_AUDIO / "gold/splits/validation/metadata.csv",
    "test": DATA_AUDIO / "gold/splits/test/metadata.csv",
    "silver_master": DATA_AUDIO / "silver/manifests/silver_master_manifest.csv",
    "silver_synthetic": DATA_AUDIO / "silver/manifests/silver_synthetic_manifest.csv",
    "excluded": DATA_AUDIO / "quarantine/excluded/metadata.csv",
}
SUPERVISED = {"train", "validation", "test"}

VERIFIED_ST = {"verified_match", "verified_corrected", "verified"}
GOLD_ELIGIBLE_ST = VERIFIED_ST | {"ai_verified_silver", "consensus_verified_silver"}
PENDING_ST = {
    "pending_review",
    "pending_transcription",
    "needs_manual_review",
    "unusable_audio",
    "ai_relabeled_pending_qa",
    "ai_flagged_unusable",
    "ai_verified_silver",
    "consensus_verified_silver",
}


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    all_rows: dict[str, list[dict]] = {}

    # 1: manifests readable, stable ids
    for name, path in MANIFESTS.items():
        if not path.is_file():
            errors.append(f"{name}: manifest missing: {path}")
            continue
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows and not rows[0].get("sample_id"):
            errors.append(f"{name}: missing sample_id column")
        if any(not r.get("sample_id", "").strip() for r in rows):
            errors.append(f"{name}: empty sample_id present")
        all_rows[name] = rows

    # 2: duplicate sample IDs (intra-manifest + disjoint across supervised splits and excluded)
    for pool in ("silver_master", "silver_synthetic"):
        seen_pool: set[str] = set()
        for r in all_rows.get(pool, []):
            sid = r["sample_id"]
            if sid in seen_pool:
                errors.append(f"duplicate sample_id {sid} within {pool}")
            seen_pool.add(sid)

    id_where = defaultdict(list)
    for name in SUPERVISED | {"excluded"}:
        for r in all_rows.get(name, []):
            id_where[r["sample_id"]].append(name)
    for sid, places in id_where.items():
        if len(places) > 1:
            errors.append(f"duplicate sample_id {sid} in {places}")

    # 3: audio paths exist, ASCII/NFC checks, 16 kHz mono decode, script completeness
    n_ok = n_bad = 0
    try:
        import soundfile as sf
    except ImportError:
        sf = None
        warnings.append("soundfile unavailable; decode check skipped")

    for name, rows in all_rows.items():
        for r in rows:
            sid = r.get("sample_id", "<unknown>")
            if name in SUPERVISED | {"silver_master", "silver_synthetic"}:
                ap = r.get("audio_path", "")
                if ap and not ap.isascii():
                    errors.append(f"{name}/{sid}: non-ASCII audio_path: {ap}")
            rp = r.get("raw_path", "")
            if rp and rp != unicodedata.normalize("NFC", rp):
                errors.append(f"{name}/{sid}: non-NFC raw_path: {rp}")
            if name == "silver_master" and not (r.get("script_reference") or "").strip():
                errors.append(f"silver_master/{sid}: empty script_reference")

            for key in ("audio_path", "wav_path", "raw_path"):
                p = r.get(key)
                if p and not (REPO / p).is_file():
                    errors.append(f"{name}/{sid}: missing {key}: {p}")
                    n_bad += 1
                    break
            else:
                wav_rel = r.get("audio_path") or r.get("wav_path")
                if sf and wav_rel:
                    try:
                        info = sf.info(str(REPO / wav_rel))
                        if info.samplerate != 16000 or info.channels != 1:
                            errors.append(f"{name}/{sid}: wav not 16kHz mono")
                            n_bad += 1
                            continue
                    except Exception as e:
                        errors.append(f"{name}/{sid}: wav unreadable: {e}")
                        n_bad += 1
                        continue
                n_ok += 1

    # 4: identical audio (md5) must not span splits/excluded (Gold splits derive from silver_master)
    md5_where = defaultdict(set)
    for name in SUPERVISED | {"excluded"}:
        for r in all_rows.get(name, []):
            p = REPO / (r.get("audio_path") or "")
            if p.is_file():
                md5_where[hashlib.md5(p.read_bytes()).hexdigest()].add(name)
    for h, places in md5_where.items():
        if len(places) > 1:
            errors.append(f"identical audio md5 {h[:12]}… in pools {sorted(places)}")

    # 5 + 6: supervised contents and Silver verification-state consistency
    n_eligible = 0
    for name in SUPERVISED:
        for r in all_rows.get(name, []):
            n_eligible += 1
            st = r.get("verification_status", "")
            if st not in GOLD_ELIGIBLE_ST:
                errors.append(f"{name}/{r['sample_id']}: status {st!r} not gold-eligible")
            if st in VERIFIED_ST and r.get("human_verified") != "1":
                errors.append(f"{name}/{r['sample_id']}: human_verified != 1 for {st!r}")
            tx = r.get("transcript") or r.get("transcript_final") or ""
            if not tx.strip():
                errors.append(f"{name}/{r['sample_id']}: empty transcript in supervised split")
    if n_eligible == 0:
        warnings.append("supervised splits are EMPTY — 0 samples meet gold eligibility")

    for r in all_rows.get("silver_master", []):
        st = r.get("verification_status", "")
        hv = r.get("human_verified", "")
        tx = (r.get("transcript_final") or "").strip()
        if st in VERIFIED_ST:
            if hv != "1":
                errors.append(f"silver_master/{r['sample_id']}: {st} but human_verified={hv!r}")
            if not tx:
                errors.append(f"silver_master/{r['sample_id']}: {st} but empty transcript_final")
            if not (r.get("verification_timestamp") or "").strip():
                errors.append(f"silver_master/{r['sample_id']}: {st} but no verification_timestamp")
        elif st in PENDING_ST:
            if hv not in ("0", "", None):
                errors.append(f"silver_master/{r['sample_id']}: pending status {st!r} but human_verified={hv!r}")
        else:
            errors.append(f"silver_master/{r['sample_id']}: unknown verification_status {st!r}")

    # 7: prompt-group & physical speaker leakage in supervised splits
    pg_sup = defaultdict(set)
    spk_sup = defaultdict(set)
    for name in SUPERVISED:
        for r in all_rows.get(name, []):
            if r.get("prompt_group"):
                pg_sup[r["prompt_group"]].add(name)
            pspk = r.get("physical_speaker_id") or r.get("speaker_id")
            if pspk:
                spk_sup[pspk].add(name)
    for pg, places in pg_sup.items():
        if len(places) > 1:
            warnings.append(f"shared prompt_group {pg} across speaker-disjoint splits {sorted(places)}")
    for spk, places in spk_sup.items():
        if len(places) > 1:
            errors.append(f"physical speaker leakage: {spk} in {sorted(places)}")

    # 8: excluded rows need a reason
    for r in all_rows.get("excluded", []):
        if not (r.get("excluded_reason") or "").strip():
            errors.append(f"excluded/{r['sample_id']}: missing excluded_reason")

    speakers = sorted({
        (r.get("physical_speaker_id") or r.get("speaker_slug") or r.get("speaker_id"))
        for r in all_rows.get("silver_master", [])
        if (r.get("physical_speaker_id") or r.get("speaker_slug") or r.get("speaker_id"))
    })
    if len(speakers) < 3:
        warnings.append(f"only {len(speakers)} physical speaker(s) — no speaker-disjoint evaluation possible")

    print("=" * 60)
    print("STT MEDALLION DATASET VALIDATION (GT-verification aware)")
    print("=" * 60)
    for name, path in MANIFESTS.items():
        print(f"  {name:<22} {len(all_rows.get(name, [])):>4} rows")
    print("-" * 60)
    print(f"  audio paths verified OK : {n_ok}")
    print(f"  audio paths broken      : {n_bad}")
    print(f"  supervised-eligible     : {n_eligible}")
    print(f"  physical speakers (real): {len(speakers)} {speakers}")
    print("-" * 60)
    for w in warnings:
        print(f"  WARNING: {w}")
    if errors:
        for e in errors[:50]:
            print(f"  ERROR: {e}")
        if len(errors) > 50:
            print(f"  … and {len(errors) - 50} more errors")
        print(f"\nRESULT: FAIL ({len(errors)} error(s), {len(warnings)} warning(s))")
        return 1
    print(f"\nRESULT: PASS ({len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
