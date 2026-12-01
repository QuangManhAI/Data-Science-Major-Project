"""Adaptive Voice user-profile package (Phase 3a).

Additive layer: per-connection UserProfile lives on the stt_server ``state``
dict, is updated from adjust intents, feeds comm conditioning in
nlu/dialogue.py, and resolves to a VieNeu voice hint in the transcript
payload. Consumes NLU output only — never the reverse.
"""

from .profile import (
    AGE_ADULT,
    AGE_CHILD,
    AGE_SENIOR,
    AGE_UNKNOWN,
    GENDER_CHILD,
    GENDER_FEMALE,
    GENDER_MALE,
    GENDER_UNKNOWN,
    PACE_NORMAL,
    PACE_SLOWER,
    VOLUME_LOUDER,
    VOLUME_NORMAL,
    UserProfile,
    attach,
    get,
    get_or_create,
    infer_age_group,
    normalize_gender,
)
from .inference import infer_profile, load_speaker_genders
from .voice_map import DEFAULT_VOICE, pick_voice

__all__ = [
    "AGE_ADULT",
    "AGE_CHILD",
    "AGE_SENIOR",
    "AGE_UNKNOWN",
    "GENDER_CHILD",
    "GENDER_FEMALE",
    "GENDER_MALE",
    "GENDER_UNKNOWN",
    "PACE_NORMAL",
    "PACE_SLOWER",
    "VOLUME_LOUDER",
    "VOLUME_NORMAL",
    "UserProfile",
    "attach",
    "get",
    "get_or_create",
    "infer_age_group",
    "normalize_gender",
    "infer_profile",
    "load_speaker_genders",
    "DEFAULT_VOICE",
    "pick_voice",
]
