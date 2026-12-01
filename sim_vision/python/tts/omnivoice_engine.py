"""Path B — TTS động: OmniVoiceEngine bọc OmniVoice (zero-shot voice cloning) theo protocol TTSEngine.

Model `g-group-ai-lab/g-omnivoice` chỉ có trong conda base; nạp LƯỜI tại lần synth đầu tiên
(thread-safe, lỗi nạp được cache để không thử nạp lại lặp lại). `voice` là speaker_id trong
SpeakerRegistry — engine resolve sang reference audio THẬT của loa đó (không dùng audio synthetic).
"""

from __future__ import annotations

import threading

import numpy as np

from tts import config
from tts.speaker_registry import SpeakerRegistry


class OmniVoiceEngine:
    """Zero-shot cloning qua OmniVoice; hợp đồng TTSEngine: synth(text, voice) -> (np.ndarray, sr)."""

    def __init__(self, registry: SpeakerRegistry, model_id: str = config.OMNIVOICE_MODEL_ID,
                 device_map: str = "cpu") -> None:
        self.registry = registry
        self.model_id = model_id
        self.device_map = device_map
        self._model = None
        self._lock = threading.Lock()
        self._load_error: Exception | None = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            raise self._load_error
        with self._lock:
            if self._model is None:
                try:
                    import torch
                    from omnivoice import OmniVoice
                    self._model = OmniVoice.from_pretrained(
                        self.model_id, device_map=self.device_map, dtype=torch.float32)
                except Exception as exc:
                    self._load_error = exc
                    raise
        return self._model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> None:
        """Giải phóng RAM khi cần (vd test bộ nhớ)."""
        with self._lock:
            self._model = None
            self._load_error = None

    def synth(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        """voice = speaker_id; speaker sai/thiếu ➔ registry tự rơi về loa mặc định (rule 5)."""
        profile = self.registry.resolve(voice)
        if profile is None:
            raise RuntimeError("không có loa nhân bản nào khả dụng trong registry")
        if profile.reference_audio_path is None:
            raise FileNotFoundError(f"speaker {profile.speaker_id} thiếu reference audio")
        model = self._ensure_model()
        # metadata.json của các loa không có transcript tham chiếu ➔ chỉ truyền ref_audio;
        # OmniVoice tự resample file 192kHz khi nhận đường dẫn.
        outs = model.generate(text, language="vi", ref_audio=str(profile.reference_audio_path))
        audio = np.asarray(outs[0] if isinstance(outs, list) else outs, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            raise RuntimeError("omnivoice trả về audio rỗng")
        sr = int(getattr(model, "sampling_rate", config.OUT_SAMPLE_RATE))
        return audio, sr

    def voices(self) -> list[str]:
        return [p.speaker_id for p in self.registry.available()]
