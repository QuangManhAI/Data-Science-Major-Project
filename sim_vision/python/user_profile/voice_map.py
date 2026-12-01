"""Profile -> VieNeu preset voice mapping.

Voice ids are the manifest ``name`` values from
``models/Vie-neu-v3-turbo/gguf/voices/manifest.json`` — display strings like
"Ngọc Huyền" (labels encode "Nam"/"Nữ" + region/style). The SpeakRequest
``voice`` field must already be one of ``engine.voices()`` when it reaches
``tts_server``, so selection happens here and the result is added to the
transcript payload as an additive ``voice`` hint.
"""

from __future__ import annotations

from typing import Iterable

from .profile import (
    AGE_CHILD,
    AGE_SENIOR,
    GENDER_CHILD,
    GENDER_FEMALE,
    GENDER_MALE,
    UserProfile,
)

# Fallback when nothing matches or the mapped voice is unavailable — mirrors
# tts config ROBOT_VOICE so an unmapped profile keeps today's behavior.
DEFAULT_VOICE = "Ngọc Huyền"

# Storytelling ("kể chuyện") presets are slower and clearer — good defaults
# for seniors; a brighter young voice for children.
_VOICE_MAP = {
    (GENDER_FEMALE, AGE_CHILD): "Trúc Ly",
    (GENDER_FEMALE, AGE_SENIOR): "Ngọc Linh",
    (GENDER_MALE, AGE_CHILD): "Trúc Ly",
    (GENDER_MALE, AGE_SENIOR): "Anh Khôi",
    (GENDER_CHILD, AGE_CHILD): "Trúc Ly",
    (GENDER_FEMALE, "adult"): "Ngọc Huyền",
    (GENDER_MALE, "adult"): "Minh Quân Pro",
    (GENDER_FEMALE, "unknown"): "Ngọc Huyền",
    (GENDER_MALE, "unknown"): "Minh Quân Pro",
    (GENDER_CHILD, "unknown"): "Trúc Ly",
}


def pick_voice(
    profile: UserProfile,
    available: Iterable[str] | None = None,
) -> str:
    """Choose a VieNeu preset name for a profile.

    An explicit ``profile.voice`` override always wins. When ``available``
    (``engine.voices()``) is given, unmapped/unavailable choices fall back to
    DEFAULT_VOICE so the hint is always sendable as a SpeakRequest voice.
    """
    if profile.voice:
        return profile.voice
    voice = _VOICE_MAP.get(
        (profile.gender, profile.age_group),
        _VOICE_MAP.get((profile.gender, "unknown"), DEFAULT_VOICE),
    )
    if available is not None:
        choices = set(available)
        if voice not in choices:
            voice = DEFAULT_VOICE if DEFAULT_VOICE in choices else next(
                iter(choices), DEFAULT_VOICE
            )
    return voice
