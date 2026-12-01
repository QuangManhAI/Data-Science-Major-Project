"""Export a flat, Hugging Face-ready Vietnamese hospital ASR dataset bundle.

Reads the verified speaker-disjoint Gold splits (`train`, `validation`, `test`)
plus audio metadata from `silver_master_manifest.csv`, then writes:
  1. `data/audio/gold/metadata.json` (committed on `feat/data`, lightweight JSON index)
  2. `data/audio/artifacts/hf_dataset/` (gitignored staging folder for `hf upload`):
       - `wav/<sample_id>.wav` (all 1,466 clean 16 kHz mono PCM-16 WAV files)
       - `metadata.json`
       - `README.md` (Hugging Face Dataset Card)

Usage:
  python src/data/stt/export_hf_dataset.py
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SILVER_MASTER_CSV = REPO / "data" / "audio" / "silver" / "manifests" / "silver_master_manifest.csv"
GOLD_DIR = REPO / "data" / "audio" / "gold"
GOLD_SPLITS_DIR = GOLD_DIR / "splits"
GOLD_METADATA_JSON = GOLD_DIR / "metadata.json"
HF_STAGE_DIR = REPO / "data" / "audio" / "artifacts" / "hf_dataset"

DATASET_REPO_ID = "notworLe/robo-helper-hospital-vi-asr"


def _load_silver_index() -> dict[str, dict[str, str]]:
    with SILVER_MASTER_CSV.open("r", encoding="utf-8", newline="") as f:
        return {row["sample_id"]: row for row in csv.DictReader(f)}


def build_records() -> tuple[list[dict], list[tuple[Path, str]]]:
    silver_by_id = _load_silver_index()
    records: list[dict] = []
    copy_plan: list[tuple[Path, str]] = []
    seen_ids: set[str] = set()

    for split_name in ("train", "validation", "test"):
        split_csv = GOLD_SPLITS_DIR / split_name / "metadata.csv"
        with split_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sid = row["sample_id"]
                assert sid not in seen_ids, f"Duplicate sample_id: {sid}"
                seen_ids.add(sid)

                src_abs = REPO / row["audio_path"]
                assert src_abs.is_file(), f"Missing WAV file: {src_abs}"
                assert src_abs.suffix.lower() == ".wav", f"Expected .wav file: {src_abs}"

                silver_row = silver_by_id[sid]
                rel_wav = f"wav/{sid}.wav"
                duration_s = round(float(silver_row["post_duration_s"]), 4)
                transcript = (row["transcript_final"] or "").strip()
                assert transcript, f"Empty transcript_final for {sid}"

                records.append(
                    {
                        "id": sid,
                        "file_name": rel_wav,
                        "audio_path": rel_wav,
                        "split": split_name,
                        "transcript": transcript,
                        "script_reference": row["script_reference"],
                        "intent": row["intent"],
                        "speaker_id": row["physical_speaker_id"],
                        "gender": row["gender"],
                        "true_age": int(row["true_age"]),
                        "region": row["region"],
                        "recording_mode": row["recording_mode"],
                        "prompt_code": row["prompt_code"],
                        "prompt_group": row["prompt_group"],
                        "duration_s": duration_s,
                        "sample_rate": 16000,
                        "channels": 1,
                        "verification_status": row["verification_status"],
                        "human_verified": row["human_verified"] == "1",
                    }
                )
                copy_plan.append((src_abs, rel_wav))

    records.sort(key=lambda r: r["id"])
    assert len(records) == 1466, f"Expected 1,466 records, got {len(records)}"
    return records, copy_plan


def build_dataset_card(records: list[dict]) -> str:
    split_counts = Counter(r["split"] for r in records)
    total_hours = sum(r["duration_s"] for r in records) / 3600.0
    speakers = len({r["speaker_id"] for r in records})
    return f"""---
language:
- vi
license: apache-2.0
task_categories:
- automatic-speech-recognition
size_categories:
- 1K<n<10K
pretty_name: Robo-Helper Hospital Vietnamese ASR Dataset
---

# {DATASET_REPO_ID}

Cleaned Vietnamese speech recognition dataset for hospital receptionist/escort robot commands.

## Dataset Structure

- `wav/<id>.wav`: **1,466** clean audio recordings (`16 kHz`, mono, PCM-16 `.wav`) from **{speakers}** physical speakers (~**{total_hours:.2f} hours** total).
- `metadata.json`: Single JSON index mapping each `id` to its `.wav` path (`wav/<id>.wav`), `split`, `transcript`, `script_reference`, `intent`, speaker attributes, and verification status.

### Speaker-Disjoint Splits

| Split | Samples |
|---|---:|
| `train` | {split_counts['train']} |
| `validation` | {split_counts['validation']} |
| `test` | {split_counts['test']} |
| **Total** | **{len(records)}** |

## Usage

```python
import json
from pathlib import Path

with open("metadata.json", encoding="utf-8") as f:
    records = json.load(f)

print(len(records), records[0]["id"], records[0]["audio_path"], records[0]["transcript"])
```
"""


def main() -> None:
    records, copy_plan = build_records()
    payload = json.dumps(records, ensure_ascii=False, indent=2) + "\n"

    GOLD_METADATA_JSON.write_text(payload, encoding="utf-8")

    wav_out_dir = HF_STAGE_DIR / "wav"
    if HF_STAGE_DIR.exists():
        shutil.rmtree(HF_STAGE_DIR)
    wav_out_dir.mkdir(parents=True, exist_ok=True)

    for src_abs, rel_wav in copy_plan:
        shutil.copy2(src_abs, HF_STAGE_DIR / rel_wav)

    (HF_STAGE_DIR / "metadata.json").write_text(payload, encoding="utf-8")
    (HF_STAGE_DIR / "README.md").write_text(build_dataset_card(records), encoding="utf-8")

    print(f"Wrote {GOLD_METADATA_JSON.relative_to(REPO)} ({len(records)} records)")
    print(f"Staged HF upload folder at {HF_STAGE_DIR.relative_to(REPO)} ({len(copy_plan)} .wav files)")


if __name__ == "__main__":
    main()
