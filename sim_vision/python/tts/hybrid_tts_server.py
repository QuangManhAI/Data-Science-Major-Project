"""Hybrid TTS server WS :8768 — Path A (WAV clone tĩnh) + Path B (OmniVoice) + fallback VieNeu.

Cùng protocol `speak`/`audio`/`error` như tts_server: `voice` được hiểu là speaker_id
(giá trị lạ ➔ loa mặc định của SpeakerRegistry), trường tuỳ chọn `announce_id` ép Path A.
Reply `audio` có thêm `route` (static|omnivoice|vieneu_fallback) + `speaker` thực tế.

Chạy (conda base — có websockets + omnivoice + soundfile; Path A chỉ cần stdlib wave):
    /opt/homebrew/anaconda3/bin/python -m tts.hybrid_tts_server [--port 8768] [--fake] [--preload]

Fallback VieNeu (rule 5) là proxy WS tới tts_server :8767 — server đó phải chạy đồng
thời trong .venv-tts nếu muốn nhánh fallback hoạt động; không có nó thì request OmniVoice
lỗi ➔ reply `error` có kiểm soát, server không treo.
"""
import argparse
import asyncio
import json
import logging
import sys

from tts import config
from tts.omnivoice_engine import OmniVoiceEngine
from tts.speaker_registry import SpeakerRegistry
from tts.static_audio import StaticAudioService
from tts.tts_engine import Synthesizer, TtsCache
from tts.tts_router import TtsRouter
from tts.tts_server import SpeakRequest, TtsServer, build_audio, build_error

log = logging.getLogger("hybrid_tts")


class HybridTtsService:
    """TtsService-ducktype cho TtsServer: route ➔ RoutedSpeech ➔ frame `audio`/`error`.

    `voices=None` nên parse_speak không chặn speaker_id lạ — TtsRouter tự resolve
    về loa mặc định (rule 4).
    """

    def __init__(self, router: TtsRouter) -> None:
        self.router = router
        self.voices: set[str] | None = None

    def process(self, req: SpeakRequest) -> str:
        try:
            res = self.router.speak(req.text, req.voice, req.announce_id)
        except Exception as e:
            log.warning("utt_id=%d error=%s: %s", req.utt_id, type(e).__name__, e)
            return build_error(req.utt_id, f"tts failed: {type(e).__name__}")
        s = res.speech
        log.info("utt_id=%d route=%s speaker=%s text_len=%d tts_ms=%.1f cache_hit=%s",
                 req.utt_id, res.route, res.speaker, len(req.text), s.tts_ms, s.cache_hit)
        msg = json.loads(build_audio(req.utt_id, s))
        msg["route"] = res.route
        msg["speaker"] = res.speaker
        return json.dumps(msg, ensure_ascii=False)


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hybrid TTS WebSocket server (static WAV + OmniVoice + VieNeu fallback)")
    p.add_argument("--port", type=int, default=config.HYBRID_TTS_WS_PORT)
    p.add_argument("--fake", action="store_true", help="FakeTTS (sóng sin) cho Path B, không nạp OmniVoice")
    p.add_argument("--preload", action="store_true", help="nạp OmniVoice ngay khi khởi động (mặc định: lazy)")
    p.add_argument("--fallback-url", default=config.VIENEU_FALLBACK_URL, help="WS tts_server VieNeu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        registry = SpeakerRegistry()
        static = StaticAudioService(registry)
        if args.fake:
            from tts.tts_engine import FakeTTS

            engine = FakeTTS(sample_rate=config.OUT_SAMPLE_RATE)
            model_version = "fake"
        else:
            engine = OmniVoiceEngine(registry)
            model_version = config.OMNIVOICE_MODEL_VERSION
        synth = Synthesizer(engine, TtsCache(config.TTS_CACHE_DIR), model_version)
    except (FileNotFoundError, RuntimeError, ImportError, ValueError) as e:
        print(f"ERROR: không khởi tạo được hybrid TTS: {e}", file=sys.stderr)
        return 1
    router = TtsRouter(static, synth, fallback_url=args.fallback_url)
    log.info("hybrid ready: %d speakers, %d announcements, engine=%s, fallback=%s",
             len(registry.available()), len(static.announcement_ids()),
             model_version, args.fallback_url)
    if args.preload and not args.fake:
        try:
            engine._ensure_model()
        except (FileNotFoundError, RuntimeError, ImportError) as e:
            print(f"ERROR: preload OmniVoice thất bại: {e}", file=sys.stderr)
            return 1
    try:
        asyncio.run(_serve_forever(TtsServer(HybridTtsService(router)), args.port))
    except KeyboardInterrupt:
        pass
    finally:
        router.close()  # huỷ backlog OmniVoice còn treo, shutdown không chờ inference cũ
    return 0


async def _serve_forever(server: TtsServer, port: int) -> None:
    ws_server = await server.start(config.TTS_WS_HOST, port)
    log.info("listening on ws://%s:%d", config.TTS_WS_HOST, port)
    await ws_server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
