"""Per-interlocutor user profile for the adaptive voice pipeline.

A UserProfile persists on the per-connection ``state`` dict in
``voice/stt_server.py`` (key ``user_profile``). It carries *user* state
(who is talking, what they need) as opposed to the *conversation* state
the dialogue engine already tracks.

Data flow (one direction only, matching the pipeline order):
    manifest.csv / session metadata -> infer_profile -> UserProfile
    adjust intents (dieu_chinh_toc_do, dieu_chinh_am_luong, nhac_lai)
        -> UserProfile.update_from_intent
    UserProfile -> comm conditioning (nlu/dialogue.py) + voice hint
        (voice/stt_server.py build_transcript payload)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

GENDER_MALE = "male"
GENDER_FEMALE = "female"
GENDER_CHILD = "child"
GENDER_UNKNOWN = "unknown"

AGE_CHILD = "child"
AGE_ADULT = "adult"
AGE_SENIOR = "senior"
AGE_UNKNOWN = "unknown"

PACE_NORMAL = "normal"
PACE_SLOWER = "slower"

VOLUME_NORMAL = "normal"
VOLUME_LOUDER = "louder"

_STATE_KEY = "user_profile"

# Adjust intents have fixed semantics in voice/intent.py: dieu_chinh_toc_do
# always means "slower", dieu_chinh_am_luong always means "louder", and
# nhac_lai means "repeat, slower".
_INTENT_TO_PREFS = {
    "dieu_chinh_toc_do": {"pace": PACE_SLOWER},
    "dieu_chinh_am_luong": {"volume": VOLUME_LOUDER},
    "nhac_lai": {"pace": PACE_SLOWER},
}

# Manifest gender values -> canonical gender. The STT manifest.csv carries a
# free-text gender column; speaker dirs ("Nam 20", "Nu 30", "Tre con") use the
# same vocabulary.
_GENDER_MAP = {
    "nam": GENDER_MALE,
    "male": GENDER_MALE,
    "m": GENDER_MALE,
    "nu": GENDER_FEMALE,
    "female": GENDER_FEMALE,
    "f": GENDER_FEMALE,
    "tre con": GENDER_CHILD,
    "child": GENDER_CHILD,
    "kid": GENDER_CHILD,
}

_AGE_BAND_RE = re.compile(r"(\d{2,3})\s*$")


def normalize_gender(raw: str | None) -> str:
    """Map a manifest/session gender string to a canonical gender."""
    if not raw:
        return GENDER_UNKNOWN
    key = re.sub(r"\s*\d+\s*$", "", raw.strip().lower())
    return _GENDER_MAP.get(key, GENDER_UNKNOWN)


def infer_age_group(speaker: str | None, gender: str = GENDER_UNKNOWN) -> str:
    """Infer age band from a speaker dir/label suffix ("Nam 50" -> senior).

    Falls back to child when the gender itself is child. Adult band starts
    below 50 to match the "Nam 20/30/50" corpus layout.
    """
    if gender == GENDER_CHILD:
        return AGE_CHILD
    if speaker:
        m = _AGE_BAND_RE.search(speaker.strip())
        if m:
            return AGE_SENIOR if int(m.group(1)) >= 50 else AGE_ADULT
    return AGE_ADULT if gender in (GENDER_MALE, GENDER_FEMALE) else AGE_UNKNOWN


@dataclass
class UserProfile:
    """Mutable per-connection user profile; updated as intents arrive."""

    speaker_id: str | None = None
    gender: str = GENDER_UNKNOWN
    age_group: str = AGE_UNKNOWN
    language: str = "vi"
    pace: str = PACE_NORMAL
    volume: str = VOLUME_NORMAL
    voice: str | None = None  # explicit VieNeu preset name override
    extra: dict[str, Any] = field(default_factory=dict)

    def update_from_intent(self, intent: str | None) -> bool:
        """Apply an adjust intent's fixed prefs. Returns True if changed."""
        prefs = _INTENT_TO_PREFS.get(intent or "")
        if not prefs:
            return False
        changed = False
        for attr, value in prefs.items():
            if getattr(self, attr) != value:
                setattr(self, attr, value)
                changed = True
        return changed

    def needs_adaptation(self) -> bool:
        """True when comm conditioning should alter the default response."""
        return (
            self.pace != PACE_NORMAL
            or self.volume != VOLUME_NORMAL
            or self.age_group in (AGE_CHILD, AGE_SENIOR)
        )

    def speech_hints(self) -> dict[str, Any]:
        """Compact hints for comm conditioning and the wire payload."""
        return {
            "pace": self.pace,
            "volume": self.volume,
            "simplify": self.age_group == AGE_CHILD,
            "formal": self.age_group == AGE_SENIOR,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "gender": self.gender,
            "age_group": self.age_group,
            "language": self.language,
            "pace": self.pace,
            "volume": self.volume,
            "voice": self.voice,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "UserProfile":
        if not data:
            return cls()
        known = {
            k: data.get(k)
            for k in ("speaker_id", "gender", "age_group", "language",
                      "pace", "volume", "voice")
            if data.get(k) is not None
        }
        profile = cls(**known)
        if isinstance(data.get("extra"), Mapping):
            profile.extra = dict(data["extra"])
        return profile


def attach(state: dict, profile: UserProfile | None = None) -> UserProfile:
    """Store a profile on the per-connection state dict; returns it."""
    profile = profile or UserProfile()
    state[_STATE_KEY] = profile
    return profile


def get(state: dict | None) -> UserProfile | None:
    """Fetch the attached profile, tolerating raw serialized dicts."""
    if not state:
        return None
    value = state.get(_STATE_KEY)
    if isinstance(value, UserProfile):
        return value
    if isinstance(value, Mapping):
        return UserProfile.from_dict(value)
    return None


def get_or_create(state: dict) -> UserProfile:
    """Return the state's profile, creating and attaching one if absent."""
    profile = get(state)
    if profile is None:
        profile = attach(state)
    return profile
