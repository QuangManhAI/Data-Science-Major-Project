# Audio Edge-Case & Failure-Handling Report — Phase 6E

**Phase:** 6E — STT server edge cases and failure handling
**Status:** PASS WITH ONE STRUCTURAL DEFECT — one unhandled exception in the NLU/profile block of `SttService.process` permanently kills the server worker, strands every queued utterance, and hangs `queue.join()` forever; all protocol-level edges behave correctly
**System under test:** `voice/stt_server.py` (`parse_utterance`, `ClipStore`, `SttService`, `SttServer`) over real websockets, `FakeTranscriber`, and injected fault NLU/profile callables
**Test suite:** `tests/voice/test_stt_edge_cases.py` — **33 test items, all green** (25 test functions; 8 parametrized cases). Run: `.venv-tts/bin/python -m pytest tests/voice/test_stt_edge_cases.py -v --noconftest` from `sim_vision/python` (`--noconftest` is required — the root `tests/conftest.py` imports vision-only `cv2`)

## 1. Scope and method

The existing suite (`test_stt_server.py`, `test_tts.py`, `test_nlu_policy.py`) already covers the happy path, most protocol errors, `check_audio`, `audio_sim` boundaries, busy rejection, and TTS protocol/cache edges. This phase targets the **uncovered seam: what happens when something downstream of transcription throws** — the NLU callables, the `user_profile` attach/pick/hints block, websocket closure mid-job, and queue bookkeeping around a dead worker.

Faults are injected three ways: exploding `nlu` callables (both tuple and dict signatures), `monkeypatch`ed `user_profile.attach`/`pick_voice`/`speech_hints`, and a `_Blocking` transcriber that lets a job be mid-flight while the websocket closes. Server tests run against a real `websockets` listener on an ephemeral port.

## 2. Scenario matrix

| # | Scenario | Expected | Actual | Result |
|---|----------|----------|--------|--------|
| S1 | `type` field missing from message | protocol error | `missing field: type` error **still echoes the bound `utt_id`** (utt_id is bound before field checks) | PASS — documented behavior |
| S2 | `snr_db`/`distance_m` = NaN, Infinity, −Infinity (Python `json.loads` literals) | rejected | `invalid field: <field>` via `math.isfinite` check | PASS |
| S3 | `snr_db` = −15 | rejected? | **accepted** — protocol has no lower bound on SNR | PASS — documented behavior |
| S4 | `bytes` message instead of `str` | handled | parses normally | PASS |
| S5 | `noise=" "` (whitespace) | rejected | passes `parse_utterance`, then `validate` fails with `noise not found:  ` — a split-check gap | PASS — documented gap |
| S6 | both `clip_id` and `noise` invalid | deterministic error | `clip not found` reported first — validate checks clip before noise | PASS |
| S7 | tuple-NLU `classify(text)` raises | error reply | exception **propagates out of `process`** — unguarded | DEFECT (D1) |
| S8 | tuple-NLU `respond(intent, slots)` raises | error reply | propagates | DEFECT (D1) |
| S9 | tuple-NLU `classify` returns wrong arity | error reply | `ValueError` propagates | DEFECT (D1) |
| S10 | dict-NLU `nlu(text, state)` raises | error reply | propagates | DEFECT (D1) |
| S11 | dict-NLU omits any of `intent`/`intent_conf`/`slots`/`response`/`action`/`target` | error reply | `KeyError` propagates (×6 parametrized) | DEFECT (D1) |
| S12 | dict-NLU returns extra keys | tolerated | transcript built normally | PASS |
| S13 | `user_profile.attach` raises | error reply | propagates | DEFECT (D1) |
| S14 | `user_profile.pick_voice` raises | error reply | propagates | DEFECT (D1) |
| S15 | `profile.speech_hints()` raises | error reply | propagates | DEFECT (D1) |
| S16 | `state=None` | profile skipped | `voice`/`speech_hints` are `null`; dict-NLU receives a temporary `{}`, not connection state | PASS |
| S17 | two utterances on one connection state | stable profile | `attach` runs exactly once; `voice` identical across both replies | PASS |
| S18 | `snr_db` = −10 render | transcript or error | transcript with `effective_snr_db ≈ −10` — louder-than-speech noise still flows through | PASS |
| S19 | `distance_m` = 50 m (gain ≈ 0.02) | silence rejected? | **still transcribes** — `check_audio` has no silence gate | PASS — documented gap |
| S20 | worker: `process` raises | error reply; worker survives | worker task **dies**; all subsequent jobs hang with no reply | DEFECT (D1) |
| S21 | job in-flight when worker dies | `task_done` runs | never runs — `queue._unfinished_tasks` stuck at 1, `queue.join()` hangs forever | DEFECT (D1) |
| S22 | jobs queued after worker dies | drained or rejected | queue grows to `queue_max`, then `stt busy` — stranded jobs are never processed nor error-replied | DEFECT (D1) |
| S23 | websocket closes while job is mid-transcription | crash or leak | send raises `ConnectionClosed` (caught), `task_done` still runs, worker survives | PASS — the one safe fault path |
| S24 | two connections, three utterances | isolated dialogue state | same connection shares `state`; new connection gets a fresh dict | PASS |
| S25 | `handle_message` direct: invalid JSON → valid → queue full | error/queued/busy | `{error, utt_id: null, invalid json}` → `None` + enqueued → `{error, utt_id: 2, stt busy}` | PASS |

## 3. Defect D1 — unguarded NLU/profile block kills the worker

`SttService.process` guards **only the audio path** — `speech → render → transcribe` at lines 213–223, which maps any exception to `stt failed: {TypeName}`. Everything after it runs bare (lines 227–242):

```python
user_profile.attach(state, user_profile.infer_profile(...))   # line 230
intent, conf, slots = self.nlu[0](text); response = self.nlu[1](intent, slots)  # 232–233
d = self.nlu(text, state if state is not None else {})        # 235 (+ KeyError on 6 required keys, 236–237)
voice = user_profile.pick_voice(profile); speech_hints = profile.speech_hints() # 241–242
```

The worker then amplifies the exposure — `SttServer._work` calls `to_thread` with no try/except (line 267):

```python
job = await self.queue.get()
reply = await asyncio.to_thread(self.service.process, job.utt, job.state)  # raise → task dies
try:
    await job.ws.send(reply)
except ConnectionClosed:
    pass
self.queue.task_done()          # unreachable once process raises
```

**Blast radius**, verified end-to-end over a live websocket:

1. One bad utterance kills the `_work` task permanently — the exception is silently stored on the task; nothing logs it, nothing restarts it.
2. The in-flight job was `get()`-ed but `task_done()` never runs → `queue.join()` **hangs forever** (`_unfinished_tasks` stuck at 1).
3. Utterances already queued are stranded — consumed by no one, error-replied to no one (`qsize` stays 2 in the test).
4. New utterances keep enqueueing until `queue_max`, then get `stt busy` — the client-visible symptom is a mix of hangs and busy errors, never a real `error` reply for the faulted job.
5. Because `handle_connection` wraps `handle_message` errors only around `parse`/`validate`, a dead worker is invisible at the connection level: messages are accepted, enqueued, and ignored.

The trigger surface is broad: any NLU exception (engine crash, malformed tuple arity, missing dict keys), any `user_profile` failure (`attach`, `pick_voice`, `speech_hints`), or any regression in `infer_profile` — and in production the dict-NLU is the G20 `DialogueEngine`, so a dialogue/policy bug takes the whole STT server down rather than one utterance.

**Fix sketch:** wrap lines 227–242 in the same `try/except` as the audio path (or a second one returning `build_error(utt_id, f"nlu failed: {type(exc).__name__}")`), and/or put a `try/finally: queue.task_done()` around the `to_thread` in `_work` so a `process` raise still releases the job and (ideally) sends an error reply. The latter alone converts silent death into per-utterance `stt failed` replies.

## 4. Other edge findings (non-defect)

- **F-A — `utt_id` binding order.** `parse_utterance` binds `utt_id` before validating `type`, so a `missing field: type` error still echoes a valid `utt_id` rather than `null`. Harmless, but asymmetric with `invalid json` (`utt_id: null`) — fine as long as clients don't assume a non-null `utt_id` implies a well-formed message.
- **F-B — parse/validate split on `noise`.** `parse_utterance` only checks `isinstance(str)`; whitespace (`" "`) is a string, so it passes parse and fails in `validate` as `noise not found:  ` (with the literal space in the message). A `.strip()` at parse would unify this with the clip check.
- **F-C — no silence gate.** `check_audio` truncates >30 s and rejects non-finite samples but never checks energy; `distance_m=50` (gain ≈ 0.02, essentially silence) still renders and transcribes. Combined with the Phase 6D hallucination finding, near-silent input is exactly where Whisper fabricates — worth a minimum-RMS floor in `check_audio` or `audio_sim`.
- **F-D — SNR has no lower bound.** `snr_db` is only `isfinite`-gated; −10 dB (noise 10× louder than speech) is accepted, rendered, and echoed back in `effective_snr_db`. Deliberately permissive for eval grids, but a server contract note is warranted.
- **F-E — `task_done` ordering is correct where it matters.** `task_done()` sits *after* the send `try/except ConnectionClosed`, so a client that disconnects mid-job doesn't leak queue count or kill the worker — the one lifecycle path that is already safe (S23).

## 5. Findings

| # | Finding | Severity |
|---|---------|----------|
| F1 | NLU/profile block in `process` (lines 227–242) is unguarded — any exception propagates | **high** |
| F2 | `_work`'s `to_thread` has no try → one exception kills the worker task permanently | **high** |
| F3 | Dead job never `task_done`s → `queue.join()` hangs forever; queued jobs stranded; server degrades to silent hangs + `stt busy` | **high** |
| F4 | Client gets no `error` reply for the faulting utterance — the fault is invisible at the protocol level | medium |
| F5 | `parse_utterance` binds `utt_id` before field validation — error replies can echo a `utt_id` from an otherwise-invalid message | low |
| F6 | Whitespace `noise` passes parse, fails validate — parse/validate split leaves a gap | low |
| F7 | `check_audio` has no silence gate — 50 m distance → near-silence still transcribes (interacts with D-phase hallucination mode) | medium |
| F8 | `snr_db` unbounded below at protocol level — −∞-style noise dominance accepted | informational |
| F9 | Send-path `ConnectionClosed` + `task_done` ordering is correct — WS-close mid-job is safe | positive |
| F10 | Per-connection `state` dict correctly shared within a connection and isolated across connections | positive |

## 6. Artifacts

- Suite: `sim_vision/python/tests/voice/test_stt_edge_cases.py` (33 items, all green, 1.84 s)
- Runner env: `.venv-tts` (Python 3.13.9, pytest 9.2.0, asyncio mode AUTO — pip-installed this phase)
- Invocation: `.venv-tts/bin/python -m pytest tests/voice/test_stt_edge_cases.py -v --noconftest` from `sim_vision/python`
- Defect loci: `sim_vision/python/voice/stt_server.py` lines 213–223 (guarded audio path), 227–242 (unguarded NLU/profile), 264–272 (`_work`/`task_done`), 274–288 (`handle_message`)
