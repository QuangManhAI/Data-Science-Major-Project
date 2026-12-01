"""Path A — TTS tĩnh: phát WAV clone sẵn (VC_01..VC_05) cho các câu thông báo cố định,
không gọi OmniVoice. Ánh xạ tập trung announce_id → câu chuẩn → file cloned_samples của từng loa;
kiểm tra tồn tại file trước khi phát, trả None để router fallback sang Path B.

Chỉ trả đường dẫn — không đọc/gh cache âm thanh vào RAM tại đây.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

from tts.speaker_registry import SpeakerProfile, SpeakerRegistry

# Ánh xạ TRUNG TÂM: announce_id → (sentence_id trong cloned_samples, câu chuẩn).
# Câu chuẩn phải khớp cột input_text của manifests/voice_cloning_manifest.csv.
ANNOUNCEMENTS: dict[str, tuple[str, str]] = {
    "greeting":   ("VC_01", "Xin chào, tôi là robot hỗ trợ tại bệnh viện."),
    "go_straight": ("VC_02", "Bạn vui lòng đi thẳng đến cuối hành lang."),
    "internal_med": ("VC_03", "Khoa Nội nằm ở tầng hai, phòng 205."),
    "ask_room":   ("VC_04", "Bạn cần tôi hỗ trợ tìm phòng khám nào?"),
    "thanks":     ("VC_05", "Cảm ơn bạn đã sử dụng dịch vụ hỗ trợ của chúng tôi."),
}

_TEXT_TO_ANNOUNCE = {unicodedata.normalize("NFC", txt).strip(): aid
                     for aid, (_, txt) in ANNOUNCEMENTS.items()}


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


class StaticAudioService:
    """Tra đường dẫn WAV tĩnh theo announce_id hoặc text khớp đúng câu chuẩn, theo loa."""

    def __init__(self, registry: SpeakerRegistry) -> None:
        self._registry = registry

    def announcement_ids(self) -> list[str]:
        return list(ANNOUNCEMENTS)

    def text_for(self, announce_id: str) -> str | None:
        entry = ANNOUNCEMENTS.get(announce_id)
        return entry[1] if entry else None

    def match_text(self, text: str) -> str | None:
        """Text vừa sinh ra khớp đúng một câu chuẩn → announce_id (để router dùng Path A)."""
        return _TEXT_TO_ANNOUNCE.get(normalize_text(text))

    def _wav(self, profile: SpeakerProfile | None, sentence_id: str) -> Path | None:
        if profile is None:
            return None
        p = profile.cloned_samples.get(sentence_id)
        return p if p is not None and p.is_file() else None

    def resolve(self, announce_id: str, speaker_id: str | None = None) -> Path | None:
        """announce_id + speaker → Path WAV 24kHz, hoặc None (router fallback Path B)."""
        entry = ANNOUNCEMENTS.get(announce_id)
        if entry is None:
            return None
        return self._wav(self._registry.resolve(speaker_id), entry[0])

    def resolve_for_text(self, text: str, speaker_id: str | None = None) -> Path | None:
        """Text đầu vào khớp câu chuẩn → Path WAV; khác → None."""
        aid = self.match_text(text)
        return self.resolve(aid, speaker_id) if aid else None
