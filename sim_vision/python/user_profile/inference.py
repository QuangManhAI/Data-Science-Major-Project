"""Speaker -> profile inference.

Sources, in priority order:
  1. STT ``manifest.csv`` (``data/processed/manifest.csv``): the ``speaker``
     and ``gender`` columns map a recorded speaker to a canonical gender.
     The file is currently header-only, so lookups degrade gracefully.
  2. Speaker-dir naming ("Nam 50", "Tre con") parsed by ``infer_age_group`` /
     ``normalize_gender`` when a speaker id arrives without a manifest row.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping

from .profile import UserProfile, infer_age_group, normalize_gender

_DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[3] / "data" / "processed" / "manifest.csv"
)


def load_speaker_genders(
    manifest_path: Path | str | None = None,
) -> dict[str, str]:
    """Build speaker_id -> canonical gender from manifest.csv.

    Missing file, missing columns or unparseable rows all yield a partial or
    empty map rather than raising — the manifest is best-effort metadata.
    """
    path = Path(manifest_path) if manifest_path else _DEFAULT_MANIFEST
    if not path.is_file():
        return {}
    genders: dict[str, str] = {}
    try:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                speaker = (row.get("speaker") or "").strip()
                gender = normalize_gender(row.get("gender"))
                if speaker and gender != "unknown":
                    genders[speaker] = gender
    except (OSError, csv.Error):
        return genders
    return genders


def infer_profile(
    speaker_id: str | None = None,
    gender: str | None = None,
    speakers: Mapping[str, str] | None = None,
) -> UserProfile:
    """Build a UserProfile for a speaker.

    ``gender`` is an explicit session hint (e.g. from the client's hello
    frame) and wins over the manifest lookup in ``speakers``.
    """
    canonical = normalize_gender(gender)
    if canonical == "unknown" and speaker_id and speakers:
        canonical = speakers.get(speaker_id, "unknown")
    if canonical == "unknown" and speaker_id:
        # Speaker dir names embed gender ("Nam 20", "Tre con").
        canonical = normalize_gender(speaker_id)
    return UserProfile(
        speaker_id=speaker_id,
        gender=canonical,
        age_group=infer_age_group(speaker_id, canonical),
    )
