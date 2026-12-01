from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import numpy as np
import pytest
from websockets.asyncio.client import connect

import user_profile
from voice import audio_sim, config
from voice.prepare_data import prepare
from voice.stt_server import (ClipStore, ProtocolError, SttServer, SttService, parse_utterance,
                              read_manifest)
from voice.transcriber import FakeTranscriber, NoSpeechError, check_speech
from voice_testutil import data_dir, script_md  # noqa: F401  (fixture)

SR = config.SAMPLE_RATE

GOOD_DICT = {"intent": "hoi_phong", "intent_conf": 0.9, "slots": {"room": "205"},
             "response": "Dạ, phòng 205.", "action": "answer", "target": "205"}


# --- helpers (giống test_stt_server.py) ---

@pytest.fixture
def store(data_dir: Path, script_md: Path) -> ClipStore:  # noqa: F811
    prepare(data_dir, script_md)
    return ClipStore(read_manifest(config.manifest_path(data_dir)), config.wav_dir(data_dir), data_dir / "noise")


def _fake(store: ClipStore) -> FakeTranscriber:
    return FakeTranscriber({c: r["text_ref"] for c, r in store.manifest.items()})


async def _start(service: SttService, queue_max: int = 4):
    srv = SttServer(service, queue_max)
    server = await srv.start("127.0.0.1", 0)
    return srv, server, f"ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}"


async def _ask(ws, msg: dict | str) -> dict:
    await ws.send(msg if isinstance(msg, str) else json.dumps(msg))
    return json.loads(await asyncio.wait_for(ws.recv(), 5))


def _utt(uid: int, clip: str = "A_07_r", **kw) -> dict:
    return {"type": "utterance", "utt_id": uid, "clip_id": clip, "distance_m": 1.0, "snr_db": 20, "noise": "none",
            **kw}


def _parse(uid: int = 1, **kw):
    return parse_utterance(json.dumps(_utt(uid, **kw)))


# --- parse_utterance: các nhánh chưa phủ ---

def test_parse_missing_type_still_echoes_utt_id() -> None:
    msg = {k: v for k, v in _utt(5).items() if k != "type"}
    with pytest.raises(ProtocolError) as ei:
        parse_utterance(json.dumps(msg))
    assert (ei.value.message, ei.value.utt_id) == ("missing field: type", 5)


@pytest.mark.parametrize("field,value", [("snr_db", "NaN"), ("snr_db", "Infinity"),
                                         ("distance_m", "Infinity"), ("distance_m", "-Infinity")])
def test_parse_non_finite_numbers_rejected(field: str, value: str) -> None:
    # json.loads chấp nhận literal NaN/Infinity của Python — _is_num phải chặn bằng isfinite.
    text = json.dumps(_utt(3)).replace(f'"snr_db": 20' if field == "snr_db" else '"distance_m": 1.0',
                                       f'"{field}": {value}')
    with pytest.raises(ProtocolError) as ei:
        parse_utterance(text)
    assert (ei.value.message, ei.value.utt_id) == (f"invalid field: {field}", 3)


def test_parse_negative_snr_db_accepted() -> None:
    # snr_db chỉ bị chặn bởi isfinite, không có ngưỡng dưới: ồn lớn hơn tiếng nói vẫn hợp lệ.
    assert parse_utterance(json.dumps(_utt(1, snr_db=-15))).snr_db == -15.0


def test_parse_bytes_message_ok() -> None:
    u = parse_utterance(json.dumps(_utt(8)).encode())
    assert u.utt_id == 8 and u.noise == "none"


def test_whitespace_noise_passes_parse_but_fails_validate(store: ClipStore) -> None:
    u = _parse(1, noise=" ")                      # str != "" ➔ parse qua
    with pytest.raises(ProtocolError) as ei:
        SttService(store, _fake(store)).validate(u)
    assert ei.value.message == "noise not found:  " and ei.value.utt_id == 1


def test_validate_checks_clip_before_noise(store: ClipStore) -> None:
    u = _parse(2, clip="Z_99_r", noise="lobby")   # cả hai đều sai ➔ báo clip trước
    with pytest.raises(ProtocolError) as ei:
        SttService(store, _fake(store)).validate(u)
    assert ei.value.message == "clip not found: Z_99_r"


# --- SttService.process: khối NLU/profile KHÔNG nằm trong try/except ---

def test_process_tuple_nlu_classify_raise_propagates(store: ClipStore) -> None:
    def boom(text: str):
        raise RuntimeError("classify exploded")
    svc = SttService(store, _fake(store), (boom, lambda i, s: ""))
    with pytest.raises(RuntimeError, match="classify exploded"):
        svc.process(_parse(1))


def test_process_tuple_nlu_respond_raise_propagates(store: ClipStore) -> None:
    def boom(intent: str, slots: dict):
        raise KeyError("no template")
    svc = SttService(store, _fake(store), (lambda t: ("hoi_phong", 1.0, {}), boom))
    with pytest.raises(KeyError):
        svc.process(_parse(1))


def test_process_tuple_nlu_bad_arity_propagates(store: ClipStore) -> None:
    svc = SttService(store, _fake(store), (lambda t: ("hoi_phong", 1.0), lambda i, s: ""))  # thiếu slots
    with pytest.raises(ValueError):
        svc.process(_parse(1))


def test_process_dict_nlu_raise_propagates(store: ClipStore) -> None:
    def boom(text: str, state: dict):
        raise RuntimeError("engine exploded")
    with pytest.raises(RuntimeError, match="engine exploded"):
        SttService(store, _fake(store), boom).process(_parse(1), {})


@pytest.mark.parametrize("missing", ["intent", "intent_conf", "slots", "response", "action", "target"])
def test_process_dict_nlu_missing_key_propagates_keyerror(store: ClipStore, missing: str) -> None:
    d = {k: v for k, v in GOOD_DICT.items() if k != missing}
    with pytest.raises(KeyError):
        SttService(store, _fake(store), lambda t, s: d).process(_parse(1), {})


def test_process_dict_nlu_extra_keys_ok(store: ClipStore) -> None:
    svc = SttService(store, _fake(store), lambda t, s: {**GOOD_DICT, "nlu_ms": 3.2, "source": "rule"})
    r = json.loads(svc.process(_parse(1), {}))
    assert (r["intent"], r["action"], r["target"]) == ("hoi_phong", "answer", "205")


def test_process_attach_failure_propagates(store: ClipStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(state, profile=None):
        raise RuntimeError("attach exploded")
    monkeypatch.setattr(user_profile, "attach", boom)
    with pytest.raises(RuntimeError, match="attach exploded"):
        SttService(store, _fake(store)).process(_parse(1), {})


def test_process_pick_voice_failure_propagates(store: ClipStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(profile, available=None):
        raise RuntimeError("voice map exploded")
    monkeypatch.setattr(user_profile, "pick_voice", boom)
    with pytest.raises(RuntimeError, match="voice map exploded"):
        SttService(store, _fake(store)).process(_parse(1), {})


def test_process_speech_hints_failure_propagates(store: ClipStore, monkeypatch: pytest.MonkeyPatch) -> None:
    class Stub:
        def speech_hints(self):
            raise ValueError("hints exploded")
    monkeypatch.setattr(user_profile, "get", lambda state: Stub())
    monkeypatch.setattr(user_profile, "pick_voice", lambda p, available=None: "v1")
    with pytest.raises(ValueError, match="hints exploded"):
        SttService(store, _fake(store)).process(_parse(1), {})


def test_process_state_none_skips_profile(store: ClipStore) -> None:
    seen: list[dict] = []
    svc = SttService(store, _fake(store), lambda t, s: seen.append(s) or GOOD_DICT)
    r = json.loads(svc.process(_parse(1), None))
    assert r["voice"] is None and r["speech_hints"] is None
    assert seen == [{}]                                     # dict-NLU nhận {} tạm, không phải state kết nối


def test_process_profile_attached_once_per_state(store: ClipStore, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    orig = user_profile.attach

    def spy(state, profile=None):
        nonlocal calls
        calls += 1
        return orig(state, profile)
    monkeypatch.setattr(user_profile, "attach", spy)
    svc = SttService(store, _fake(store))
    state: dict = {}
    r1 = json.loads(svc.process(_parse(1), state))
    r2 = json.loads(svc.process(_parse(2), state))
    assert calls == 1
    assert r1["voice"] is not None and r1["speech_hints"] is not None
    assert r2["voice"] == r1["voice"]


# --- SttService.process: audio-path biên ---

def test_process_negative_snr_renders_transcript(store: ClipStore) -> None:
    r = json.loads(SttService(store, _fake(store)).process(_parse(1, snr_db=-10, noise="white")))
    assert r["type"] == "transcript" and r["effective_snr_db"] == pytest.approx(-10.0, abs=0.01)


def test_process_extreme_distance_still_transcribes(store: ClipStore) -> None:
    # check_audio không chặn audio câm: 50 m ➔ gain 0.02 nhưng vẫn ra transcript.
    r = json.loads(SttService(store, _fake(store)).process(_parse(1, distance_m=50.0)))
    assert r["type"] == "transcript" and r["text"] and r["audio_s"] == pytest.approx(1.4, abs=0.06)


def test_process_silent_audio_rejected_no_speech(store: ClipStore, monkeypatch: pytest.MonkeyPatch) -> None:
    # Speech toàn 0 (im lặng tuyệt đối) ➔ "no speech detected", không gọi STT/NLU.
    monkeypatch.setattr(store, "speech", lambda clip_id: np.zeros(2 * SR, dtype=np.float32))
    r = json.loads(SttService(store, _fake(store)).process(_parse(1)))
    assert r == {"type": "error", "utt_id": 1, "message": "no speech detected"}


def test_process_empty_transcript_rejected_no_speech(store: ClipStore) -> None:
    # Model trả "" (audio không rõ lời) ➔ không suy intent từ hư không.
    r = json.loads(SttService(store, FakeTranscriber({})).process(_parse(1)))
    assert r == {"type": "error", "utt_id": 1, "message": "no speech detected"}


def test_process_no_speech_never_reaches_nlu(store: ClipStore, monkeypatch: pytest.MonkeyPatch) -> None:
    # Im lặng ➔ NLU không chạy: tránh vòng hội thoại rác trên audio hỏng.
    calls: list[str] = []

    def rec(text: str, state: dict) -> dict:
        calls.append(text)
        return GOOD_DICT
    monkeypatch.setattr(store, "speech", lambda clip_id: np.zeros(SR, dtype=np.float32))
    r = json.loads(SttService(store, _fake(store), rec).process(_parse(1), {}))
    assert r["message"] == "no speech detected" and calls == []


def test_check_speech_rejects_broadband_noise() -> None:
    # Crest phổ: tone/tiếng nói có đỉnh rõ (crest ≥ 30) ➔ qua; nhiễu trắng
    # phổ phẳng (crest đo ≈ 16) ➔ NoSpeechError; im lặng ➔ NoSpeechError.
    t = np.arange(2 * SR, dtype=np.float64) / SR
    check_speech((0.05 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32))
    white = np.random.default_rng(0).standard_normal(2 * SR).astype(np.float32)
    with pytest.raises(NoSpeechError):
        check_speech(white)
    with pytest.raises(NoSpeechError):
        check_speech(np.zeros(2 * SR, dtype=np.float32))


def test_process_white_noise_rejected_no_speech(store: ClipStore, monkeypatch: pytest.MonkeyPatch) -> None:
    # Nhiễu trắng đi vào kênh speech ➔ bị chặn trước transcriber, NLU không chạy.
    white = np.random.default_rng(0).standard_normal(2 * SR).astype(np.float32)
    monkeypatch.setattr(store, "speech", lambda clip_id: white)
    r = json.loads(SttService(store, _fake(store)).process(_parse(1)))
    assert r == {"type": "error", "utt_id": 1, "message": "no speech detected"}


def test_check_speech_keeps_babble_structure() -> None:
    # Babble được ghép từ clip tiếng nói thật ➔ phổ có cấu trúc (crest ≫ 30)
    # nên gate không chặn — babble được coi là tiếng nói nền hợp lệ, không phải nhiễu vô cấu trúc.
    t = np.arange(2 * SR, dtype=np.float64) / SR
    sources = [(0.05 * np.sin(2 * np.pi * f * t)).astype(np.float32) for f in (180.0, 320.0, 470.0)]
    babble = audio_sim.make_babble(sources, 2 * SR, np.random.default_rng(0))
    check_speech(babble)


# --- SttServer: worker sống sót sau process raise ---

def _boom_nlu(text: str, state: dict) -> dict:
    raise RuntimeError("nlu exploded")


async def test_worker_survives_process_exception(store: ClipStore) -> None:
    # Request lỗi ➔ error có cấu trúc cho utt đó; worker tiếp tục phục vụ.
    srv, server, url = await _start(SttService(store, _fake(store), _boom_nlu))
    async with server, connect(url) as ws:
        r1 = await _ask(ws, _utt(1))
        assert r1 == {"type": "error", "utt_id": 1, "message": "stt failed: RuntimeError"}
        assert not srv._worker.done()
        r2 = await _ask(ws, _utt(2))
        assert r2 == {"type": "error", "utt_id": 2, "message": "stt failed: RuntimeError"}


async def test_failed_job_still_task_done_join_completes(store: ClipStore) -> None:
    # task_done() chạy trong finally dù process raise ➔ join() không treo.
    srv, server, url = await _start(SttService(store, _fake(store), _boom_nlu))
    async with server, connect(url) as ws:
        await ws.send(json.dumps(_utt(1)))
        await asyncio.wait_for(srv.queue.join(), 5)
        assert srv.queue._unfinished_tasks == 0


async def test_queued_jobs_all_answered_after_failures(store: ClipStore) -> None:
    # Giữ worker bận ➔ hàng đầy ➔ busy; rồi mọi job xếp hàng vẫn được trả lời.
    tr = _Blocking({c: r["text_ref"] for c, r in store.manifest.items()})
    srv, server, url = await _start(SttService(store, tr, _boom_nlu), queue_max=2)
    async with server, connect(url) as ws:
        await ws.send(json.dumps(_utt(1)))
        assert await asyncio.to_thread(tr.started.wait, 5)
        await ws.send(json.dumps(_utt(2)))
        await ws.send(json.dumps(_utt(3)))
        assert await _ask(ws, _utt(4)) == {"type": "error", "utt_id": 4, "message": "stt busy"}
        await asyncio.to_thread(tr.gate.set)
        got = [json.loads(await asyncio.wait_for(ws.recv(), 5)) for _ in range(3)]
        assert {r["utt_id"] for r in got} == {1, 2, 3}
        assert all(
            r["type"] == "error" and r["message"] == "stt failed: RuntimeError" for r in got
        )
        assert srv.queue._unfinished_tasks == 0 and not srv._worker.done()


class _Blocking(FakeTranscriber):
    def __init__(self, texts: dict[str, str]) -> None:
        super().__init__(texts)
        self.started = threading.Event()
        self.gate = threading.Event()

    def transcribe(self, audio: np.ndarray, sr: int, clip_id: str | None = None) -> str:
        self.started.set()
        self.gate.wait(5)
        return super().transcribe(audio, sr, clip_id)


async def test_ws_close_mid_job_still_task_done_worker_survives(store: ClipStore) -> None:
    tr = _Blocking({c: r["text_ref"] for c, r in store.manifest.items()})
    srv, server, url = await _start(SttService(store, tr))
    async with server:
        ws = await connect(url)
        await ws.send(json.dumps(_utt(1)))
        assert await asyncio.to_thread(tr.started.wait, 5)
        await ws.close()                                    # đóng khi job đang xử lý
        await asyncio.to_thread(tr.gate.set)
        for _ in range(100):                                # send raise ConnectionClosed ➔ vẫn task_done
            if srv.queue._unfinished_tasks == 0:
                break
            await asyncio.sleep(0.02)
        assert srv.queue._unfinished_tasks == 0
        assert not srv._worker.done()                       # worker sống, sẵn sàng job tiếp


async def test_state_dict_shared_per_connection(store: ClipStore) -> None:
    seen: list[int] = []

    def rec(text: str, state: dict) -> dict:
        seen.append(id(state))
        return GOOD_DICT
    srv, server, url = await _start(SttService(store, _fake(store), rec))
    async with server, connect(url) as ws1:
        await _ask(ws1, _utt(1))
        await _ask(ws1, _utt(2))
        async with connect(url) as ws2:
            await _ask(ws2, _utt(3))
    assert seen[0] == seen[1] != seen[2]                    # cùng kết nối cùng state; kết nối mới state mới


async def test_handle_message_direct_error_none_and_busy(store: ClipStore) -> None:
    srv = SttServer(SttService(store, _fake(store)), queue_max=1)   # không start ➔ không worker
    err = await srv.handle_message("{bad", None)                    # ws chỉ được cất vào _Job
    assert json.loads(err) == {"type": "error", "utt_id": None, "message": "invalid json"}
    assert await srv.handle_message(json.dumps(_utt(1)), None) is None
    assert srv.queue.qsize() == 1
    busy = await srv.handle_message(json.dumps(_utt(2)), None)
    assert json.loads(busy) == {"type": "error", "utt_id": 2, "message": "stt busy"}
