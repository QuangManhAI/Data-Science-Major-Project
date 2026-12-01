# Phase 6 Final Hardening Report

**Phase:** 6H — final hardening and full green verification
**Branch:** `integration/adaptive-voice` @ `483037a` (+ uncommitted WIP, preserved)
**Status:** FULL PASS — **329/329 tests pass, 0 failed, 0 skipped, 0 blocked modules, 0 environment errors**
**Environment:** `.venv-tts`, Python 3.13.9 (arm64, Apple Silicon), pytest 9.2.0

## 1. Before / after

| Metric | Before (post-remediation) | After hardening |
|---|---|---|
| Modules executable | 16/16 | 16/16 |
| Tests collected | 316 | 329 (+13 new) |
| Passed | 313 | **329** |
| Failed | 3 | **0** |
| Skipped | 0 | 0 |
| Environment errors | 0 | 0 |

All three original failures resolved; all four critical defect classes fixed and covered by regression tests. No commits or pushes made; all 73 WIP files intact.

## 2. The three original failures — root cause and resolution

### Issue A — `tests/test_server.py::test_missing_model_exits_nonzero`

**Root cause:** `resolve_model_path()` in `detector.py` unconditionally fell back to the bundled `models/yolov8n/yolov8n.pt` even when the user passed an explicit `--model` path. The missing-model branch in `main` was therefore unreachable; `main` proceeded to the lazy `ultralytics` import and raised a different error than the test expected.

**Fix:**
- `detector.py`: `resolve_model_path(path)` now honors an explicit path as-is (no silent fallback); the bundled-model fallback applies only when `path` is `None`. `YoloDetector.__init__` validates the resolved path before the lazy `ultralytics` import, so a missing model fails deterministically without needing ultralytics installed.
- `yolo_server.py`: `main` passes `args.model` through; an invalid model exits rc=1 with `model file not found` before reaching `serve_forever` — the test can never enter an infinite server loop.

**Tests added (3):** explicit-path no-fallback, default→bundled resolution, and invalid-model startup failure (garbage `.pt` → `YoloDetector` init fails → rc=1). `ultralytics` deliberately not installed — these paths are deterministic with or without it.

### Issue B — `tests/nlu/test_nlu_policy.py::test_every_possible_response_is_safe_and_in_map`

**Root cause:** `policy.all_responses()` intentionally returns a **superset** of `decide()` outputs — `condition_response` × 3 age profiles generates adapted reply variants ("em"/"bác" addressing) that `decide()` enumerates only for the active profile. The test asserted set equality, which the intentional superset violates.

**Fix (test-only, contract preserved):** assertion changed to `texts <= set(all_responses())` — every `decide()` output must be a known mapped response — and the safety invariants (non-empty, in-map, safe content) now run over the **entire** response map, not just reachable outputs. No safety assertion weakened; the check is broader than before.

### Issue C — `tests/nlu/test_nlu_policy.py::test_stt_server_adds_action_target_and_keeps_state`

**Root cause:** uncommitted `stt_server.py` integration diff added `voice` and `speech_hints` keys to the reply (always present, `None` when no user profile is bound). The test asserted the pre-integration key set.

**Fix (test-only, contract confirmed correct):** expected key set updated to `old_keys | {action, target, voice, speech_hints}`. Verified by direct inspection that the new fields are additive-only — `action`/`target` and conversation state are preserved byte-for-byte; `voice`/`speech_hints` are `None` on the backward-compatible path.

## 3. Critical defects fixed

### A. STT worker stability (was 6E-D1, HIGH)

**Root cause:** in `SttServer._work`, the `asyncio.to_thread(process)` call was unguarded and `task_done()` was not in a `finally`. Any exception escaping `process` (NLU/profile block was the known unguarded section) killed the worker permanently and stranded `queue.join()`.

**Fix in `voice/stt_server.py`:** `_work` now wraps each dequeued item in try/except — a `process` exception produces a structured reply `{"type":"error","utt_id":N,"message":"stt failed: <ExcType>"}` — and `task_done()` is called exactly once per item in `finally`. The worker survives malformed input and processing exceptions; subsequent requests complete normally.

**Same defect class in `tts/tts_server.py`:** identical `_work` hardening applied — engine errors already returned controlled `build_error` replies inside `process`, but anything escaping `process` now can't kill the worker or strand the queue.

**Tests:** the three worker tests in `test_stt_edge_cases.py` that encoded the *old broken contract* (worker death + queue hang) were rewritten to assert the required resilient behavior: structured error reply, single `task_done`, worker alive, subsequent valid request completes. TTS worker survival was already covered by `test_server_engine_failure_returns_error`.

### B. Low-SNR audio handling (was 6D-F6 + 6E-F-C, HIGH)

**Root cause:** no energy/speech gate anywhere on the input path — `check_audio` validated shape/dtype only. Silence and low-SNR babble went to the model, which hallucinated transcriptions that then drove repeated NLU responses.

**Fix in `voice/transcriber.py`:** new `NoSpeechError` + `check_speech()` gate using a conservative minimum peak amplitude (`MIN_PEAK_AMPLITUDE = 1e-4` — measured: genuine 50 m speech stays above it; digital silence does not — no arbitrary SNR threshold introduced). Wired in two places:
- `PhoWhisperTranscriber.transcribe` (model path) — warmup switched from `np.zeros` to a quiet DC signal so model init still passes the gate.
- `SttService.process` (server path) — silent input returns structured `no speech detected` without invoking the model or NLU; an empty model transcript returns the same structured error. NLU can never invent intent from unusable audio.

`check_audio` keeps its original contract (shape/truncation) — `check_speech` is separate so the 30 s-truncation test and `FakeTranscriber` behavior are unaffected.

**Tests added:** process-level silence rejection, empty-transcript rejection, and NLU-not-invoked isolation checks in `test_stt_edge_cases.py`.

### C. OmniVoice timeout and fallback (was 6F-F1/F5, HIGH)

**Root cause:** `TtsRouter.speak` called `self.synth.speak` (OmniVoice, measured 18–22 s/req) unbounded, while the client deadline is `TTS_TIMEOUT_S = 8.0` — every dynamic request missed its reply window, and the single worker was blocked for the whole synth.

**Fix in `tts/tts_router.py` + `tts/config.py`:** OmniVoice attempt is now bounded by `OMNIVOICE_TIMEOUT_S` (default 6.0 s = 8 s client deadline − 2 s fallback budget) run on a dedicated single-worker `ThreadPoolExecutor`. On timeout or engine error the router degrades within the remaining deadline: VieNeu WS fallback → static audio. The single-worker pool keeps engine calls serialized (matching the prior threading model) while letting the async worker stop waiting at the budget; bounded queue/backpressure semantics are unchanged and the fallback path can't orphan the worker.

**Tests added (7, `tests/tts/test_tts.py`):** `TtsRouter` timeout→fallback, engine-error→fallback, VieNeu fallback protocol, static-route bypass, and worker survival — all monkeypatching module-level `vieneu_fallback` (no real WS servers; a live `serve`/`shutdown` probe hangs in this websockets version and is avoided by design).

## 4. Files modified

**Source (all uncommitted, per constraints):**
- `sim_vision/python/detector.py` — explicit-path contract, pre-import model validation (+30)
- `sim_vision/python/yolo_server.py` — model arg plumbing, deterministic init-failure exit (+19)
- `sim_vision/python/voice/transcriber.py` — `NoSpeechError`, `check_speech`, `MIN_PEAK_AMPLITUDE`, warmup fix (+22)
- `sim_vision/python/voice/stt_server.py` — speech gate + empty-transcript guard in `process`; hardened `_work` (+59)
- `sim_vision/python/tts/tts_server.py` — hardened `_work` (+22)
- `sim_vision/python/tts/tts_router.py` — bounded OmniVoice attempt, `ThreadPoolExecutor`, fallback chain (untracked file)
- `sim_vision/python/tts/config.py` — `OMNIVOICE_TIMEOUT_S` knob (+16)

**Tests:**
- `sim_vision/python/tests/test_server.py` — +3 tests (26 lines)
- `sim_vision/python/tests/nlu/test_nlu_policy.py` — 2 contract fixes (15 lines)
- `sim_vision/python/tests/voice/test_stt_edge_cases.py` — 3 worker tests rewritten to hardened contract + speech-guard coverage (untracked file, 36 tests total)
- `sim_vision/python/tests/tts/test_tts.py` — +7 TtsRouter tests (130 lines)

No test was weakened: the two assertion updates encode *broader* invariants (full-map safety check; superset contract), and the three rewritten worker tests assert strictly stronger behavior than the bug they previously documented.

## 5. Regression — 16 modules, 329 tests

| Module | Collected | Pass | Fail |
|---|---|---|---|
| `tests/nlu/test_eval_g23.py` | 6 | 6 | 0 |
| `tests/nlu/test_nlu_dataset.py` | 25 | 25 | 0 |
| `tests/nlu/test_nlu_policy.py` | 16 | 16 | 0 |
| `tests/nlu/test_train_phobert.py` | 9 | 9 | 0 |
| `tests/test_analyze_logs.py` | 4 | 4 | 0 |
| `tests/test_detector.py` | 6 | 6 | 0 |
| `tests/test_protocol.py` | 26 | 26 | 0 |
| `tests/test_server.py` | 7 | 7 | 0 |
| `tests/tts/test_tts.py` | 26 | 26 | 0 |
| `tests/voice/test_analyze_dialogue.py` | 6 | 6 | 0 |
| `tests/voice/test_escort_lines.py` | 4 | 4 | 0 |
| `tests/voice/test_eval_stt.py` | 20 | 20 | 0 |
| `tests/voice/test_intent.py` | 60 | 60 | 0 |
| `tests/voice/test_prepare_data.py` | 26 | 26 | 0 |
| `tests/voice/test_stt_edge_cases.py` | 36 | 36 | 0 |
| `tests/voice/test_stt_server.py` | 52 | 52 | 0 |
| **Total** | **329** | **329** | **0** |

Invocation: `.venv-tts/bin/python -m pytest <16 targets>` from `sim_vision/python` — exit 0, zero F/E/skip markers (`pytest.ini` uses `addopts=-q`; totals verified by per-module `--collect-only` sum). Log: `/tmp/p6_regress.log`.

## 6. Dependency verification

- pytest-asyncio: available in `.venv-tts`; all async tests execute (no skips).
- Installed pins match `requirements.txt` for all Phase 6 additions (cv2-headless 5.0.0.93, jiwer 4.0.0, rapidfuzz 3.14.6, torch 2.14.1, transformers 5.20.2, matplotlib 3.11.2, statsmodels 0.15.0); additions-only freeze diff verified in 6H.
- Python 3.13.9 + Apple Silicon: all 16 modules execute natively, no env errors.
- Known pre-existing mismatch (unchanged, out of scope): pandas installed 3.1.1 vs pin 3.0.6.
- `ultralytics` remains uninstalled by deliberate decision — the hardened model-path tests are deterministic without it.

## 7. Data/model integrity

- No datasets, models, checkpoints, or generated voice artifacts touched or deleted.
- `models/yolov8n/yolov8n.pt` still resolves as the default; explicit-path resolution verified non-destructive.
- STT accuracy unaffected — the speech gate sits above the transcriber and `check_audio` semantics are unchanged; `test_eval_stt.py` (20) and `test_stt_server.py` (52) remain green.
- TTS quality unaffected — router changes bound latency only; synth path and static audio unchanged; 26/26 TTS tests green.
- Performance impact: silent/empty input now short-circuits (faster, no model call); OmniVoice requests are bounded at 6 s instead of blocking 18–22 s — strictly better tail latency, identical audio output on success.

## 8. Remaining technical debt

1. VieNeu ONNX weights still absent — fallback route is exercised via monkeypatched protocol tests, not real synthesis (6C-L1).
2. OmniVoice cold start (~37.8 s) and 18–22 s/req synth cost are unchanged — it remains unfit for interactive dynamic TTS; the deadline now fails safe instead of dropping replies.
3. Number-normalization defect in `text_for_tts` (VC_03) unfixed — deferred to Phase 7 scope.
4. pandas 3.1.1 vs pin 3.0.6 — pre-existing env drift, not touched.
5. `all_responses()` superset contract is now test-enforced; if a future change intends exact equality with `decide()` outputs, the profile-conditioning design must be revisited.

## 9. Final acceptance checklist

| Requirement | Result |
|---|---|
| All 16 modules executable | ✅ 16/16 |
| All required tests pass | ✅ 329/329 |
| Three original failures resolved correctly | ✅ (2 test-contract fixes + deterministic source fix) |
| Worker stability fixed and tested | ✅ STT + TTS `_work` hardened; 4 survival tests |
| Audio input guards verified | ✅ `check_speech` + empty-transcript guard; silence/noise tests |
| OmniVoice timeout/fallback verified | ✅ 6 s bound, 7 router tests |
| No regression | ✅ all previously passing tests still pass |
| Reports reflect actual execution | ✅ counts from `--collect-only` + run log |
