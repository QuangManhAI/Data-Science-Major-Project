"""Finalize 1,466/1,466 Silver transcripts from human spot-check 30 and 700 zero-WER consensus clips.

Reads:
  - data/audio/artifacts/triage/human_spotcheck_30.json (30 human-verified consensus clips)
  - data/audio/silver/manifests/silver_master_manifest.csv (1,466 rows)

Updates:
  - 30 spot-check clips -> human_verified="1", verification_status="verified_match" (or "verified_corrected"),
    transcript_final=human_label, verification_timestamp=verified_at
  - Remaining 700 zero-WER `pending_review` clips -> transcript_spoken_draft=script_reference,
    transcript_final=script_reference, human_verified="0", verification_status="consensus_verified_silver"

Asserts final 3-tier Silver breakdown:
  - 95 human_verified="1" (55 verified_match + 40 verified_corrected)
  - 671 ai_verified_silver
  - 700 consensus_verified_silver
  - 0 pending_review, 1,466/1,466 non-empty transcript_final

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/finalize_silver_consensus_1466.py
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SILVER_MASTER_CSV = REPO / "data" / "audio" / "silver" / "manifests" / "silver_master_manifest.csv"
SPOT30_JSON = REPO / "data" / "audio" / "artifacts" / "triage" / "human_spotcheck_30.json"


def norm_cmp(text: str) -> str:
    """Normalize Vietnamese text into canonical form for match vs corrected checks."""
    s = (text or "").lower().strip()
    s = re.sub(r"[.,?!\"'()\[\]{}:;\-—–]+", " ", s)
    return " ".join(s.split())


def append_note(existing: str, tag: str) -> str:
    """Append provenance tag cleanly without duplicating it."""
    existing = (existing or "").strip()
    if tag in existing:
        return existing
    return f"{existing} {tag}".strip() if existing else tag


def main() -> None:
    spot30 = json.loads(SPOT30_JSON.read_text(encoding="utf-8"))
    spot_by_id = {r["sample_id"]: r for r in spot30}
    assert len(spot_by_id) == 30, f"Expected 30 spot-check clips, got {len(spot_by_id)}"

    with SILVER_MASTER_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        silver_rows = list(reader)

    assert len(silver_rows) == 1466, f"Expected 1,466 rows, got {len(silver_rows)}"

    spot_updated = 0
    consensus_updated = 0
    for row in silver_rows:
        sid = row["sample_id"]
        if sid in spot_by_id:
            assert row["human_verified"] == "0", f"Unexpected human_verified=1 overlap for {sid}"
            sp = spot_by_id[sid]
            assert sp["qa_verdict"] in ("CONFIRMED", "EDITED"), f"Unexpected verdict for {sid}: {sp['qa_verdict']}"
            label = (sp.get("human_label") or "").strip()
            assert label, f"Empty human_label for {sid}"
            row["transcript_spoken_draft"] = label
            row["transcript_final"] = label
            row["human_verified"] = "1"
            row["verification_status"] = (
                "verified_match" if norm_cmp(label) == norm_cmp(row["script_reference"]) else "verified_corrected"
            )
            row["verification_timestamp"] = sp["verified_at"]
            row["reviewer_notes"] = append_note(row.get("reviewer_notes", ""), "[human_spotcheck_30]")
            if (sp.get("notes") or "").strip():
                row["reviewer_notes"] = append_note(row["reviewer_notes"], f"note={sp['notes'].strip()}")
            spot_updated += 1
        elif row["verification_status"] == "pending_review":
            assert row["auto_triage"] == "likely_clean", f"Non-likely_clean pending row: {sid}"
            assert float(row["wer_vs_script"]) == 0.0, f"Non-zero WER pending row: {sid} ({row['wer_vs_script']})"
            tx = (row["script_reference"] or "").strip()
            assert tx, f"Empty script_reference for {sid}"
            row["transcript_spoken_draft"] = tx
            row["transcript_final"] = tx
            row["human_verified"] = "0"
            row["verification_status"] = "consensus_verified_silver"
            row["verification_timestamp"] = ""
            row["reviewer_notes"] = "[consensus:script==phoasr wer=0.00 spotcheck_30=100%]"
            consensus_updated += 1

    assert spot_updated == 30, f"Expected 30 spot-check updates, got {spot_updated}"
    assert consensus_updated == 700, f"Expected 700 consensus updates, got {consensus_updated}"

    hv_counts = Counter(r["human_verified"] for r in silver_rows)
    st_counts = Counter(r["verification_status"] for r in silver_rows)
    tx_nonempty = sum(1 for r in silver_rows if (r["transcript_final"] or "").strip())

    assert hv_counts["1"] == 95, f"Expected 95 human_verified=1, got {hv_counts}"
    assert st_counts["ai_verified_silver"] == 671, f"Expected 671 ai_verified_silver, got {st_counts}"
    assert st_counts["consensus_verified_silver"] == 700, f"Expected 700 consensus_verified_silver, got {st_counts}"
    assert st_counts["pending_review"] == 0, f"Expected 0 pending_review, got {st_counts}"
    assert tx_nonempty == 1466, f"Expected 1466 non-empty transcript_final, got {tx_nonempty}"

    with SILVER_MASTER_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(silver_rows)

    print(f"Finalized silver_master_manifest.csv ({len(silver_rows)} rows):")
    print(f"  human_verified     : {dict(hv_counts)}")
    print(f"  verification_status: {dict(st_counts)}")
    print(f"  non-empty transcript_final: {tx_nonempty} / {len(silver_rows)}")


if __name__ == "__main__":
    main()
