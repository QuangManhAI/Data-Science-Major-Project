"""Promote 65 human-verified and 421 ai_verified_silver rows in silver_master_manifest.csv.

Reads:
  - data/audio/artifacts/triage/human_qa_50.json (50 stratified human QA verdicts)
  - data/audio/artifacts/benchmarks/gemini_relabel_20/predictions/human_gold_20.json (20 benchmark verdicts; 15 non-overlapping)
  - data/audio/artifacts/triage/gemini_relabel_486.json (486 tiered Neon->Carbon +1.0s relabels)

Updates ONLY the 486 triaged rows in:
  - data/audio/silver/manifests/silver_master_manifest.csv
Leaving all 980 `likely_clean` rows untouched (`pending_review`, `human_verified="0"`).

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/apply_human_qa_50.py
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SILVER_MASTER_CSV = REPO / "data" / "audio" / "silver" / "manifests" / "silver_master_manifest.csv"
QA50_JSON = REPO / "data" / "audio" / "artifacts" / "triage" / "human_qa_50.json"
GOLD20_JSON = REPO / "data" / "audio" / "artifacts" / "benchmarks" / "gemini_relabel_20" / "predictions" / "human_gold_20.json"
RELABEL_486_JSON = REPO / "data" / "audio" / "artifacts" / "triage" / "gemini_relabel_486.json"


def norm_cmp(text: str) -> str:
    """Normalize Vietnamese text for match vs corrected comparison."""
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
    qa50 = json.loads(QA50_JSON.read_text(encoding="utf-8"))
    gold20 = json.loads(GOLD20_JSON.read_text(encoding="utf-8"))
    relabel_486 = json.loads(RELABEL_486_JSON.read_text(encoding="utf-8"))

    relabel_by_id = {r["sample_id"]: r for r in relabel_486}
    assert len(relabel_by_id) == 486, f"Expected 486 relabel records, got {len(relabel_by_id)}"

    # Build 65 unique human-verified records (human_qa_50 takes precedence on 5 overlaps)
    human_by_id: dict[str, dict] = {}
    for g in gold20:
        sid = g["sample_id"]
        if g["human_status"] != "VERIFIED":
            continue
        label = (g.get("human_gold_label") or "").strip()
        assert label, f"Empty verified label in human_gold_20 for {sid}"
        human_by_id[sid] = {
            "label": label,
            "verified_at": g["verified_at"],
            "source_tag": "[human_gold_20]",
            "notes": (g.get("human_notes") or "").strip(),
        }

    for q in qa50:
        sid = q["sample_id"]
        assert q["qa_verdict"] in ("CONFIRMED_GEMINI", "EDITED"), f"Unexpected QA50 verdict for {sid}: {q['qa_verdict']}"
        label = (q.get("human_label") or "").strip()
        assert label, f"Empty human_label in human_qa_50 for {sid}"
        human_by_id[sid] = {
            "label": label,
            "verified_at": q["verified_at"],
            "source_tag": f"[human_qa_50:{q['stratum']}]",
            "notes": (q.get("notes") or "").strip(),
        }

    assert len(human_by_id) == 65, f"Expected 65 unique human-verified clips, got {len(human_by_id)}"

    with SILVER_MASTER_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        silver_rows = list(reader)

    assert len(silver_rows) == 1466, f"Expected 1466 rows, got {len(silver_rows)}"

    human_applied = 0
    ai_applied = 0
    for row in silver_rows:
        sid = row["sample_id"]
        if sid in human_by_id:
            h = human_by_id[sid]
            label = h["label"]
            row["transcript_spoken_draft"] = label
            row["transcript_final"] = label
            row["human_verified"] = "1"
            row["verification_status"] = (
                "verified_match" if norm_cmp(label) == norm_cmp(row["script_reference"]) else "verified_corrected"
            )
            row["verification_timestamp"] = h["verified_at"]
            row["reviewer_notes"] = append_note(row.get("reviewer_notes", ""), h["source_tag"])
            if h["notes"]:
                row["reviewer_notes"] = append_note(row["reviewer_notes"], f"note={h['notes']}")
            human_applied += 1
        elif sid in relabel_by_id:
            r = relabel_by_id[sid]
            label = (r.get("corrected_label") or "").strip()
            assert label and r["status"] != "UNUSABLE_AUDIO", f"Unexpected empty/unusable in 421 AI pool: {sid}"
            row["transcript_spoken_draft"] = label
            row["transcript_final"] = label
            row["human_verified"] = "0"
            row["verification_status"] = "ai_verified_silver"
            row["verification_timestamp"] = ""
            ai_applied += 1

    assert human_applied == 65, f"Expected 65 human rows updated, got {human_applied}"
    assert ai_applied == 421, f"Expected 421 AI rows updated, got {ai_applied}"

    with SILVER_MASTER_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(silver_rows)

    st_counts = Counter(r["verification_status"] for r in silver_rows)
    hv_counts = Counter(r["human_verified"] for r in silver_rows)
    tx_nonempty = sum(1 for r in silver_rows if (r["transcript_final"] or "").strip())
    print(f"Updated silver_master_manifest.csv ({len(silver_rows)} rows):")
    print(f"  human_verified     : {dict(hv_counts)}")
    print(f"  verification_status: {dict(st_counts)}")
    print(f"  non-empty transcript_final: {tx_nonempty} / {len(silver_rows)}")


if __name__ == "__main__":
    main()
