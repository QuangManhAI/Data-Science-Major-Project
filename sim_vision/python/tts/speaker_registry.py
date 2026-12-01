"""Sổ đăng ký giọng nhân bản (OmniVoice) — quét đệ quy `data/processed/voice_cloning/` tìm thư mục lá
chứa `metadata.json`, đọc `evaluation.json`, lọc loa hỏng/thiếu reference, chọn loa mặc định.

Không ghi/xoá gì trong dataset: chỉ đọc. Loa chưa đánh giá chất lượng xong (MOS "pending_manual_evaluation")
được gắn cờ `quality_pending=True`; M30/M50/F30_03 KHÔNG được chọn mặc định tự động.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from tts import config

CLONED_SAMPLE_GLOB = "VC_*.wav"
# Loa từng có vấn đề chất lượng trong đánh giá tay trước đây: không bao giờ chọn làm mặc định,
# chỉ dùng khi người dùng chỉ định rõ.
QUALITY_REVIEW_SUFFIXES = ("M30", "M50", "F30_03")


@dataclass(frozen=True)
class SpeakerProfile:
    """Một lá trong cây voice_cloning (metadata.json + reference/ + cloned_samples/)."""

    speaker_id: str               # id đầy đủ từ metadata.json, vd "Lê Hà_Nữ 20_B"
    display_name: str             # phần cuối của id, vd "B"
    gender: str                   # "nam" | "nữ" | "trẻ con" | "unknown" — suy ra từ age_group/nhánh
    age_group: str
    profile_dir: Path
    reference_audio_path: Path | None      # reference/reference_selected.wav (audio THẬT, không phải synthetic)
    cloned_samples: dict[str, Path]        # {"VC_01": path, ...}
    metadata_path: Path
    evaluation_path: Path | None
    status: str                            # metadata.json "status"
    eval_complete: bool                    # outputs_decode_ok == outputs_expected
    quality_pending: bool                  # MOS/intelligibility chưa chấm tay
    needs_review: bool                     # thuộc nhóm M30/M50/F30_03
    missing: list[str] = field(default_factory=list)  # artefact bị thiếu

    @property
    def available(self) -> bool:
        return self.status == "completed" and self.eval_complete and self.reference_audio_path is not None \
            and bool(self.cloned_samples) and not self.missing


def _infer_gender(speaker_id: str, age_group: str) -> str:
    s = unicodedata.normalize("NFC", f"{speaker_id} {age_group}").lower()
    if "trẻ con" in s or "tre con" in s:
        return "trẻ con"
    if "nữ" in s or "female" in s:
        return "nữ"
    if "nam" in s or "male" in s:
        return "nam"
    return "unknown"


def _needs_review(speaker_id: str) -> bool:
    tail = speaker_id.replace(" ", "_").rsplit("_", 1)[-1]
    return any(speaker_id.endswith(sfx) or tail == sfx for sfx in QUALITY_REVIEW_SUFFIXES)


def _load_profile(leaf: Path) -> SpeakerProfile | None:
    meta_path = leaf / "metadata.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    speaker_id = meta.get("speaker_id")
    if not speaker_id:
        speaker_id = "_".join(leaf.relative_to(config.VOICE_CLONING_DIR).parts)
    missing: list[str] = []

    ref = leaf / "reference" / "reference_selected.wav"
    if not ref.is_file():
        ref = leaf / "reference" / "reference_original.wav"
    if not ref.is_file():
        missing.append("reference")
        ref = None

    cloned_dir = leaf / "cloned_samples"
    cloned = {p.stem: p for p in sorted(cloned_dir.glob(CLONED_SAMPLE_GLOB))} if cloned_dir.is_dir() else {}
    if not cloned:
        missing.append("cloned_samples")

    eval_path = leaf / "evaluation.json"
    eval_complete = False
    quality_pending = True
    if eval_path.is_file():
        try:
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            eval_complete = ev.get("outputs_decode_ok") == ev.get("outputs_expected") and \
                ev.get("outputs_expected") is not None
            quality_pending = "pending" in str(ev.get("similarity_mos", "")).lower() or \
                "pending" in str(ev.get("intelligibility", "")).lower()
        except (OSError, json.JSONDecodeError):
            missing.append("evaluation")
            eval_path = None
    else:
        missing.append("evaluation")
        eval_path = None

    return SpeakerProfile(
        speaker_id=speaker_id,
        display_name=speaker_id.rsplit("_", 1)[-1],
        gender=_infer_gender(speaker_id, str(meta.get("age_group", ""))),
        age_group=str(meta.get("age_group", "")),
        profile_dir=leaf,
        reference_audio_path=ref,
        cloned_samples=cloned,
        metadata_path=meta_path,
        evaluation_path=eval_path,
        status=str(meta.get("status", "unknown")),
        eval_complete=eval_complete,
        quality_pending=quality_pending,
        needs_review=_needs_review(speaker_id),
        missing=missing,
    )


class SpeakerRegistry:
    """Bảng speaker_id ➔ SpeakerProfile, nạp động từ đĩa. Không cache file âm thanh trong RAM."""

    def __init__(self, root: Path = config.VOICE_CLONING_DIR) -> None:
        self.root = Path(root)
        self._profiles: dict[str, SpeakerProfile] = {}
        self.reload()

    def reload(self) -> None:
        self._profiles.clear()
        if not self.root.is_dir():
            return
        for meta in sorted(self.root.rglob("metadata.json")):
            prof = _load_profile(meta.parent)
            if prof is not None:
                self._profiles[prof.speaker_id] = prof

    def speakers(self) -> list[SpeakerProfile]:
        return list(self._profiles.values())

    def available(self) -> list[SpeakerProfile]:
        return [p for p in self._profiles.values() if p.available]

    def flagged(self) -> list[SpeakerProfile]:
        """Loa thiếu artefact hoặc đang chờ đánh giá chất lượng / cần review."""
        return [p for p in self._profiles.values() if p.missing or p.needs_review or not p.eval_complete]

    def get(self, speaker_id: str) -> SpeakerProfile | None:
        return self._profiles.get(speaker_id)

    def resolve(self, speaker_id: str | None) -> SpeakerProfile | None:
        """speaker_id hợp lệ & available ➔ profile; sai/thiếu ➔ loa mặc định; không có ➔ None."""
        if speaker_id:
            p = self._profiles.get(speaker_id)
            if p is not None and p.available:
                return p
        return self.default()

    def default(self) -> SpeakerProfile | None:
        """Loa mặc định: env TTS_DEFAULT_SPEAKER nếu hợp lệ, ngược lại loa available đầu tiên
        KHÔNG thuộc nhóm cần review (M30/M50/F30_03)."""
        env = config.TTS_DEFAULT_SPEAKER
        if env:
            p = self._profiles.get(env)
            if p is not None and p.available:
                return p
        for p in sorted(self.available(), key=lambda x: x.speaker_id):
            if not p.needs_review:
                return p
        avail = self.available()
        return avail[0] if avail else None
