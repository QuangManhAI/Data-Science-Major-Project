"""Path C — TTS Router: chọn đường tổng hợp theo quy tắc deterministic (test được).

Thứ tự quyết định cho mỗi request `speak(text, voice)`:
1. Text khớp câu chuẩn + WAV clone tồn tại đúng định dạng ➔ STATIC (không gọi model nào).
2. Còn lại ➔ OMNIVOICE (Path B: Synthesizer = chuẩn hóa + cache + postprocess quanh OmniVoiceEngine).
3. OmniVoice lỗi/chưa nạp được/quá OMNIVOICE_TIMEOUT_S ➔ VIENEU_FALLBACK: proxy CÓ GIỚI HẠN
   tới tts_server VieNeu (VIENEU_FALLBACK_URL, mặc định ws://127.0.0.1:8767) trong thời gian
   còn lại của TTS_TIMEOUT_S — speaker clone không chuyển được sang VieNeu nên fallback luôn
   dùng ROBOT_VOICE.
4. Cả ba đều hỏng ➔ raise ➔ server trả `error` có kiểm soát (robot không bị kẹt).

Router chỉ chạy trong worker thread (asyncio.to_thread) nên mọi I/O ở đây đều đồng bộ.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
import uuid
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from tts import config
from tts.static_audio import StaticAudioService
from tts.tts_engine import Speech, Synthesizer

log = logging.getLogger("tts_router")

ROUTE_STATIC = "static"
ROUTE_OMNIVOICE = "omnivoice"
ROUTE_FALLBACK = "vieneu_fallback"


@dataclass(frozen=True)
class RoutedSpeech:
    speech: Speech
    route: str
    speaker: str   # speaker_id thực tế đã dùng (sau khi resolve/default)


def read_wav_pcm16(path: Path, sample_rate: int = config.OUT_SAMPLE_RATE) -> bytes:
    """Đọc WAV 24kHz mono PCM16 (cloned samples). Sai định dạng ➔ ValueError ➔ router fallback."""
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != sample_rate:
            raise ValueError(f"wav sai định dạng: {path.name} "
                             f"({w.getnchannels()}ch/{w.getsampwidth()*8}bit/{w.getframerate()}Hz)")
        return w.readframes(w.getnframes())


def vieneu_fallback(text: str, timeout_s: float = config.TTS_TIMEOUT_S,
                    url: str = config.VIENEU_FALLBACK_URL) -> Speech:
    """Gọi tts_server VieNeu hiện có qua WS đồng bộ với timeout chặt; trả Speech PCM16."""
    from websockets.sync.client import connect

    t0 = time.perf_counter()
    req = {"type": "speak", "utt_id": 0, "text": text, "voice": config.ROBOT_VOICE}
    with connect(url, open_timeout=timeout_s, close_timeout=timeout_s) as ws:
        ws.send(json.dumps(req, ensure_ascii=False))
        msg = json.loads(ws.recv(timeout=timeout_s))
    if msg.get("type") == "error":
        raise RuntimeError(f"vieneu fallback: {msg.get('message', 'error')}")
    if msg.get("type") != "audio" or not isinstance(msg.get("pcm16_b64"), str):
        raise RuntimeError(f"vieneu fallback: reply không hợp lệ ({msg.get('type')})")
    pcm = base64.b64decode(msg["pcm16_b64"])
    sr = int(msg.get("sample_rate", config.OUT_SAMPLE_RATE))
    tts_ms = (time.perf_counter() - t0) * 1000.0
    return Speech(pcm, sr, len(pcm) / 2 / sr, tts_ms, bool(msg.get("cache_hit")))


class TtsRouter:
    """Định tuyến speak() theo bảng quy tắc; mọi nhánh đều trả RoutedSpeech hoặc raise."""

    def __init__(self, static: StaticAudioService, synth: Synthesizer,
                 fallback_url: str = config.VIENEU_FALLBACK_URL,
                 omnivoice_timeout_s: float = config.OMNIVOICE_TIMEOUT_S) -> None:
        self.static = static
        self.synth = synth      # Synthesizer bọc OmniVoiceEngine (normalize + cache + postprocess)
        self.fallback_url = fallback_url
        self.omnivoice_timeout_s = omnivoice_timeout_s
        self._registry = static._registry
        # 1 worker riêng: giới hạn được thời gian CHỜ OmniVoice mà không chạy 2 call
        # engine đồng thời (engine zero-shot không thread-safe). Future quá hạn chạy
        # nốt trong pool rồi bị bỏ qua — request kế tiếp vẫn lấy kết quả nếu xong kịp.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omnivoice")
        # _fut = inference đang chạy/chạy nốt trong pool. Không submit thêm task khi
        # nó chưa xong: tránh chất đống call cũ (mỗi call đốt cả một inference) và
        # giữ tối đa 1 task trong hàng đợi. Lock vì speak() chạy đồng thời qua to_thread.
        self._fut: Future | None = None
        self._fut_lock = threading.Lock()

    def _submit(self, text: str, speaker: str) -> Future | None:
        """Submit 1 inference; None nếu đang có task chưa xong (không chất hàng đợi)."""
        with self._fut_lock:
            if self._fut is not None and not self._fut.done():
                return None
            self._fut = self._pool.submit(self.synth.speak, text, speaker)
            return self._fut

    def close(self) -> None:
        """Dừng pool mà không đợi task dở: hủy task xếp hàng, task đang chạy chạy nốt
        rồi thread thoát (không có cách nào giết thread sync đang chạy trong Python)."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _speaker(self, voice: str) -> str:
        p = self._registry.resolve(voice)
        return p.speaker_id if p is not None else voice

    def speak(self, text: str, voice: str, announce_id: str | None = None) -> RoutedSpeech:
        t0 = time.perf_counter()
        path = (self.static.resolve(announce_id, voice) if announce_id
                else self.static.resolve_for_text(text, voice))
        speaker = self._speaker(voice)
        if path is not None:
            try:
                pcm = read_wav_pcm16(path)
                ms = (time.perf_counter() - t0) * 1000.0
                return RoutedSpeech(Speech(pcm, config.OUT_SAMPLE_RATE,
                                           len(pcm) / 2 / config.OUT_SAMPLE_RATE, ms, False),
                                    ROUTE_STATIC, speaker)
            except (wave.Error, EOFError, OSError, ValueError):
                pass  # file hỏng/sai định dạng ➔ rule 3: rơi xuống Path B
        fut = self._submit(text, speaker)
        if fut is None:
            log.warning("omnivoice đang bận task cũ (speaker=%s) — rơi xuống VieNeu",
                        speaker)
        else:
            try:
                return RoutedSpeech(fut.result(timeout=self.omnivoice_timeout_s),
                                    ROUTE_OMNIVOICE, speaker)
            except TimeoutError:
                log.warning("omnivoice quá %.1fs (speaker=%s) — rơi xuống VieNeu",
                            self.omnivoice_timeout_s, speaker)
            except Exception as e:
                log.warning("omnivoice lỗi (speaker=%s, %s) — rơi xuống VieNeu",
                            speaker, type(e).__name__)
        remain = max(0.5, config.TTS_TIMEOUT_S - (time.perf_counter() - t0))
        speech = vieneu_fallback(text, timeout_s=remain, url=self.fallback_url)
        return RoutedSpeech(speech, ROUTE_FALLBACK, config.ROBOT_VOICE)
