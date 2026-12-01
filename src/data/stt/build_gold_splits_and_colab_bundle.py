"""Build speaker-disjoint Gold splits (Train/Val/Test) and package a portable Colab zip bundle.

Outputs:
  - data/audio/gold/splits/{train,validation,test}/metadata.csv
  - data/audio/artifacts/evaluation/human_gold_95_manifest.csv
  - data/audio/artifacts/colab/gold_asr_colab_bundle.zip (gitignored ~110 MB portable bundle)

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/build_gold_splits_and_colab_bundle.py
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SILVER_MASTER_CSV = REPO / "data" / "audio" / "silver" / "manifests" / "silver_master_manifest.csv"
GOLD_SPLITS_DIR = REPO / "data" / "audio" / "gold" / "splits"
EVAL_DIR = REPO / "data" / "audio" / "artifacts" / "evaluation"
COLAB_DIR = REPO / "data" / "audio" / "artifacts" / "colab"

TEST_SPEAKERS = {
    "Le_Ha_Nam_20_A",
    "Le_Ha_Nu_20_B7",
    "Le_Ha_Nu_30_F30_04",
    "Phuong_Uyen_Nu_10",
    "Le_Ha_Nu_62_F50",
}
VAL_SPEAKERS = {
    "Le_Ha_Nam_30_M30",
    "Le_Ha_Nu_20_B1",
    "Le_Ha_Nu_30_F30_01",
    "Phuong_Uyen_Nam_10",
    "Le_Ha_Nam_50_M50",
}

SPLIT_FIELDS = [
    "sample_id",
    "audio_path",
    "physical_speaker_id",
    "speaker_slug",
    "true_age",
    "gender",
    "region",
    "recording_mode",
    "prompt_code",
    "prompt_group",
    "intent",
    "script_reference",
    "transcript",
    "transcript_final",
    "verification_status",
    "human_verified",
]


def format_csv_str(fieldnames: list[str], rows: list[dict]) -> str:
    """Serialize rows to an in-memory UTF-8 CSV string."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main() -> None:
    assert not (TEST_SPEAKERS & VAL_SPEAKERS), "TEST_SPEAKERS and VAL_SPEAKERS must be disjoint"

    with SILVER_MASTER_CSV.open("r", encoding="utf-8", newline="") as f:
        silver_rows = list(csv.DictReader(f))
    assert len(silver_rows) == 1466, f"Expected 1,466 Silver rows, got {len(silver_rows)}"

    all_speakers = {r["physical_speaker_id"] for r in silver_rows}
    assert len(all_speakers) == 23, f"Expected 23 physical speakers, got {len(all_speakers)}"
    assert TEST_SPEAKERS <= all_speakers and VAL_SPEAKERS <= all_speakers

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    colab_splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    human_95: list[dict] = []

    silver_wav_root = REPO / "data" / "audio" / "silver" / "wav" / "real_voice"

    for r in sorted(silver_rows, key=lambda x: x["sample_id"]):
        tx = (r.get("transcript_final") or "").strip()
        assert tx, f"Empty transcript_final for {r['sample_id']}"
        spk = r["physical_speaker_id"]
        if spk in TEST_SPEAKERS:
            split_name = "test"
        elif spk in VAL_SPEAKERS:
            split_name = "validation"
        else:
            split_name = "train"

        base_row = {
            "sample_id": r["sample_id"],
            "audio_path": r["audio_path"],
            "physical_speaker_id": spk,
            "speaker_slug": r["speaker_slug"],
            "true_age": r["true_age"],
            "gender": r["gender"],
            "region": r["region"],
            "recording_mode": r["recording_mode"],
            "prompt_code": r["prompt_code"],
            "prompt_group": r["prompt_group"],
            "intent": r["intent"],
            "script_reference": r["script_reference"],
            "transcript": tx,
            "transcript_final": tx,
            "verification_status": r["verification_status"],
            "human_verified": r["human_verified"],
        }
        splits[split_name].append(base_row)

        src_abs = REPO / r["audio_path"]
        assert src_abs.is_file(), f"Missing WAV: {src_abs}"
        rel_inside_zip = "wav/" + src_abs.relative_to(silver_wav_root).as_posix()
        colab_splits[split_name].append({**base_row, "audio_path": rel_inside_zip, "_src_abs": src_abs})

        if r["human_verified"] == "1":
            human_95.append({**base_row, "split": split_name})

    # Verify strict speaker disjointness and expected row counts
    split_spks = {k: {r["physical_speaker_id"] for r in v} for k, v in splits.items()}
    assert not (split_spks["train"] & split_spks["validation"])
    assert not (split_spks["train"] & split_spks["test"])
    assert not (split_spks["validation"] & split_spks["test"])
    assert len(splits["train"]) + len(splits["validation"]) + len(splits["test"]) == 1466
    assert len(human_95) == 95, f"Expected 95 human_verified=1 clips, got {len(human_95)}"

    for split_name, rows in splits.items():
        out_dir = GOLD_SPLITS_DIR / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / "metadata.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SPLIT_FIELDS)
            w.writeheader()
            w.writerows(rows)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    human_95_csv = EVAL_DIR / "human_gold_95_manifest.csv"
    with human_95_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*SPLIT_FIELDS, "split"])
        w.writeheader()
        w.writerows(human_95)

    # Package portable zip bundle for Google Drive -> Colab
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = COLAB_DIR / "gold_asr_colab_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        written_wavs: set[str] = set()
        for split_name, rows in colab_splits.items():
            clean_rows = [{k: r[k] for k in SPLIT_FIELDS} for r in rows]
            zf.writestr(f"splits/{split_name}/metadata.csv", format_csv_str(SPLIT_FIELDS, clean_rows))
            for r in rows:
                arc = r["audio_path"]
                if arc not in written_wavs:
                    zf.write(r["_src_abs"], arcname=arc)
                    written_wavs.add(arc)
        # Include diagnostic 95-clip manifest with zip-relative paths too
        diag_rows = []
        rel_map = {r["sample_id"]: r["audio_path"] for rows in colab_splits.values() for r in rows}
        for r in human_95:
            diag_rows.append({**r, "audio_path": rel_map[r["sample_id"]]})
        zf.writestr("evaluation/human_gold_95_manifest.csv", format_csv_str([*SPLIT_FIELDS, "split"], diag_rows))

    print("Built speaker-disjoint Gold splits:")
    for s in ("train", "validation", "test"):
        rows = splits[s]
        spks = sorted(split_spks[s])
        regs = dict(Counter(r["region"] for r in rows))
        modes = dict(Counter(r["recording_mode"] for r in rows))
        print(f"  {s:10s}: {len(rows):4d} clips ({len(rows)/1466*100:5.1f}%) | {len(spks):2d} speakers | region={regs} | mode={modes}")
    print(f"  human_gold_95_manifest.csv: {len(human_95)} rows (by split: {dict(Counter(r['split'] for r in human_95))})")
    print(f"  Colab zip bundle: {zip_path.relative_to(REPO)} ({zip_path.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
