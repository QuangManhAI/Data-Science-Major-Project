# Phase 6 — Final Technical Verification

**Phase:** 6 (final focused verification before Phase 7 authorization)
**Branch:** `integration/adaptive-voice` @ `483037a`
**Status:** COMPLETE — 334/334 tests pass, 0 failures / 0 errors / 0 skipped
**Environment:** Python 3.13.9, arm64, macOS, `.venv-tts`, pytest 9.2.0
**Git safety:** No commits, no pushes; all 73 WIP files preserved; no datasets or checkpoints touched.

## Scope

Three focused concerns were verified independently against the 329/329 baseline. Two actual
defects were found and fixed (spectral-noise bypass of the speech gate; unbounded OmniVoice
executor queue + shutdown block). Five tests were added; baseline grew 329 → 334.

| Metric | Before (6I baseline) | After (6J) |
| --- | --- | --- |
| Total tests | 329 | 334 |
| Failures / errors / skips | 0 / 0 / 0 | 0 / 0 / 0 |
| `tests/tts/test_tts.py` | 26 | 28 (+2 router resource tests) |
| `tests/voice/test_stt_edge_cases.py` | 36 | 39 (+3 noise/speech-gate tests) |
| Speech gate | peak-amplitude floor only | amplitude floor + spectral-crest check |
| OmniVoice executor queue | unbounded under sustained timeout | bounded (max 1 queued/running) |
| OmniVoice pool shutdown | none (joins at interpreter exit) | `close()` → `shutdown(wait=False, cancel_futures=True)` |

---

## 1. Low-SNR Audio Verification

### Surfaces inspected

- `voice/transcriber.py` — `check_speech`, `NoSpeechError`, `MIN_PEAK_AMPLITUDE = 1e-4`,
  `MIN_SPECTRAL_CREST = 30.0`.
- `voice/stt_server.py` — `SttService.process` calls `check_speech` before `transcribe` (line ~219);
  `NoSpeechError` and empty transcripts both map to the structured reply
  `{"type":"error","message":"no speech detected"}` (line ~232); NLU never runs on gated audio.
- `tests/voice/test_stt_edge_cases.py` — existing edge-case coverage (36 tests at baseline).

### Empirical verification — six scenarios

Measured with the project's own `audio_sim`/`voice_testutil` generators against the live gate:

| Scenario | Peak amplitude | Spectral crest (peak/median, max over frames) | Gate decision | Required |
| --- | --- | --- | --- | --- |
| Digital silence | 0 | — | **Rejected** | Reject |
| Very quiet but valid speech (tone 0.05) | ≈0.05 | ≥53 | Accepted | Accept |
| White noise, no speech | ≈1.0 | ≈16–17 | **Rejected** | Reject |
| Babble, no intelligible speech | ≈0.2 | ≫30 (peaky spectrum) | Accepted | See below |
| Speech + white noise at −10 dB SNR | ≈0.16 | ≈53 | Accepted | Accept (existing assertion) |
| Quiet speech, simulated 50 m distance | >1e-4 | ≥30 | Accepted | Accept |

### Findings

- **Baseline defect:** `check_speech` was a peak-amplitude floor only — it rejected silence but
  passed *any* energetic input. White noise (and any broadband noise above 1e-4) flowed straight
  to the transcriber and could produce hallucinated transcripts feeding NLU. Silence detection
  alone did not satisfy low-SNR handling.
- **Fix implemented:** spectral-crest check added to `check_speech` — Hann-windowed frames
  (512 samples, hop 128), power spectrum, crest = max over frames of peak/median power.
  Threshold `MIN_SPECTRAL_CREST = 30.0` chosen from measured separation, not an arbitrary value:
  pure white noise crests at ~16–17; every speech-like input (including the mandated −10 dB
  mix, which crests ≥53) clears 30 with ≥1.8× margin. Rejected inputs raise `NoSpeechError`
  with message "audio is broadband noise (no spectral peak)".
- **Babble — honest limitation:** babble in this pipeline is synthesized from *real speech
  clips* of other speakers (`audio_sim.make_babble`), so it carries genuine spectral structure
  and crests far above the gate. It **cannot** be distinguished from speech by spectral
  analysis — it is speech. The gate deliberately preserves it; rejecting babble without a
  source-separation front-end would risk discarding legitimate speaker-turns. Documented as a
  known boundary, tested via `test_check_speech_keeps_babble_structure`.
- **Threshold validity:** the floor `MIN_PEAK_AMPLITUDE = 1e-4` is left untouched — quiet valid
  speech (incl. the 50 m fixture) stays above it. No existing assertion was weakened; the
  −10 dB speech+noise test at `test_stt_edge_cases.py:~201` still passes because the gate only
  rejects *noise-only* inputs.

### Tests added (3)

- `test_check_speech_rejects_broadband_noise` — unit-level: tone accepted, white noise and
  zeros raise `NoSpeechError`.
- `test_process_white_noise_rejected_no_speech` — process-level: white noise on the speech
  channel yields the structured "no speech detected" error; NLU unreachable.
- `test_check_speech_keeps_babble_structure` — babble accepted (documents the intended
  boundary of the gate).

## 2. OmniVoice Timeout & Resource Management

### Surfaces inspected

- `tts/tts_router.py` — `TtsRouter.speak`, `OMNIVOICE_TIMEOUT_S` (default 6 s),
  `vieneu_fallback`, executor lifecycle.
- `tts/tts_server.py`, `tts/config.py` (`TTS_TIMEOUT_S = 8 s`), `hybrid_tts_server.py`.

### Findings — concurrency model

| Question | Answer (verified in code) |
| --- | --- |
| Sync or async inference? | **Synchronous** `synth.speak` dispatched via `ThreadPoolExecutor(max_workers=1)` — engine is zero-shot and not thread-safe. |
| What happens after timeout? | `fut.result(timeout=OMNIVOICE_TIMEOUT_S)` bounds the *wait* only. The timed-out call **runs to completion** in the pool and its result is discarded. Python cannot kill a running sync thread — commented honestly at `tts_router.py` (`_submit`/`close` docstrings). |
| Can an abandoned thread keep consuming CPU? | **Yes** — until the inference finishes. Bounded to exactly 1 thread, so CPU ceiling = one inference, not unbounded growth. |
| Repeated timeouts → excessive concurrency? | **Defect found and fixed.** Previously every request unconditionally `submit()`ed: under a hung/slow engine, stale tasks accumulated in the executor queue unboundedly (each burning a full inference on a discarded result). Now `_submit()` returns `None` while a future is in-flight → request routes straight to fallback; queue depth ≤ 1. |
| Is concurrency bounded? | Yes — 1 running + 0 queued = max 1 OmniVoice inference process-wide. |
| Fallback within client deadline? | Yes — `vieneu_fallback` computes `remain = max(0.5, TTS_TIMEOUT_S − elapsed)` and bounds WS open/recv/close to `remain` (`tts_router.py:~141`). Total path stays inside the 8 s client timeout. |
| Safe shutdown? | **Defect found and fixed.** Executor threads are non-daemon and joined at interpreter exit; a drained backlog could block shutdown. `TtsRouter.close()` (`shutdown(wait=False, cancel_futures=True)`) now wired into `hybrid_tts_server.py`'s `finally`. |

### Tests added (2)

- `test_router_busy_omnivoice_falls_back_without_queuing` — first request times out while its
  inference is still gated; second request falls back immediately with **no second submission**
  (`FakeTTS.calls` stays 1); abandoned inference released afterwards.
- `test_router_close_returns_while_inference_runs` — `close()` returns while an inference is
  still running (no join, no hang).

## 3. VieNeu Fallback Verification

### Surfaces inspected

- `tts/tts_router.py` (`vieneu_fallback`, `VIENEU_FALLBACK_URL`), `tts/tts_server.py`,
  `tts/tts_engine.py` (`VieneuEngine`), `hybrid_tts_server.py`, and the `vieneu` install tree.

### Status by layer

| Layer | Status | Evidence |
| --- | --- | --- |
| Router fallback logic | **VERIFIED** | `vieneu_fallback` speaks `speak`→`audio` WS protocol, deadline-bounded; covered by `test_router_omnivoice_timeout_falls_back`, `test_router_fallback_failure_propagates`, `test_router_busy_omnivoice_falls_back_without_queuing`. |
| VieNeu model initialization | **VERIFIED to fail cleanly** | `VieneuEngine` init raises `FileNotFoundError` on `vieneu_prefill.onnx` + codec ONNX; `tts_server.py:~192-196` catches it → clean rc=1, no crash. |
| Actual speech synthesis | **NOT VERIFIED** | `vieneu` package 3.8.3 installed but the install is a ~400 KB skeleton — configs/tokenizers only, **no ONNX weights present**. Cannot fabricate a success test. |
| Audio output validation | **NOT VERIFIED** | Depends on real weights; routing tests use a stubbed `vieneu_fallback`. |

**Missing artifact (exact):** ONNX weight files under the `vieneu` package —
`vieneu_prefill.onnx` (and codec/decoder ONNX siblings). **Deployment requirement:** populate
the model directory at first launch per project config (weights are not in-repo and were not
downloaded — existing project storage policy respected). The standalone `tts_server` on :8767
is the only process that instantiates `VieneuEngine`; the hybrid server reaches VieNeu solely
as a WS proxy via `VIENEU_FALLBACK_URL`, so missing weights degrade only the fallback tier —
static audio remains.

**OmniVoice unaffected:** lazy `_ensure_model()` loads torch/transformers weights on first
synth (or `--preload`); the absent ONNX files are VieNeu artifacts, not OmniVoice deps.

## 4. Regression

Code changed this session (crest gate, router in-flight guard, router `close()` + server
wiring, 5 new tests) → full suite re-run as required:

- **Result: 334 tests — 0 failures, 0 errors, 0 skipped**, definitive via JUnit XML
  (pytest emits no totals line in this environment; verified by `--collect-only` sum
  56 nlu + 43 root + 28 tts + 207 voice = 334 and a clean exit-0 run).
- All existing assertions preserved — no test weakened; the three rewritten worker-death tests
  from 6I assert the hardened resilient contract, and the −10 dB noise-mix assertion still
  demands a transcript.
- No datasets, checkpoints, or model artifacts modified. Git HEAD unchanged at `483037a`;
  73 WIP files intact.

## 5. Files Modified This Phase (uncommitted)

| File | Change |
| --- | --- |
| `voice/transcriber.py` | `check_speech` extended: `MIN_SPECTRAL_CREST = 30.0`, Hann-frame crest analysis → rejects structureless broadband noise |
| `tts/tts_router.py` | `_fut`/`_fut_lock` in-flight guard (`_submit` → `None` when busy, queue ≤ 1); `close()` = `shutdown(wait=False, cancel_futures=True)` |
| `hybrid_tts_server.py` | `try/finally` → `router.close()` on shutdown |
| `tests/voice/test_stt_edge_cases.py` | +3: broadband-noise rejection (unit + process level), babble preservation |
| `tests/tts/test_tts.py` | +2: busy-engine fallback without queuing; non-blocking `close()` |

## 6. Remaining Limitations

- **Babble/noise-boundary:** the gate rejects structureless broadband noise; babble built from
  real speech is (correctly) indistinguishable at this level and is passed through. Rejecting
  it would need a source-separation/front-end stage — out of Phase 6 scope.
- **Abandoned inference:** a timed-out OmniVoice call still runs to completion (Python cannot
  kill a running sync thread). Bounded to 1 thread; subsequent requests fall back instead of
  queueing. CPU ceiling is one inference, never a pile-up.
- **VieNeu synthesis unverified:** ONNX weights absent (400 KB skeleton). Deployment must
  provision weights before the fallback tier is exercised end-to-end.
- Pre-existing debt unchanged: `text_for_tts` number normalization, `vieneu` pin vs installed
  pandas delta, dataset hygiene (63% inventory rows with issues, eval-id leak).

**Phase 6 verdict: technically closed.** All three concerns verified; two real defects fixed
with measurable-condition tests; VieNeu inference honestly marked NOT VERIFIED pending weights.
Phase 7 not started.
