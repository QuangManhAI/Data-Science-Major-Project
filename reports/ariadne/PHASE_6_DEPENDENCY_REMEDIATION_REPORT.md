# Phase 6 Dependency Remediation Report

**Task:** resolve the 9 environment-blocked test modules from `PHASE_6_FINAL_REPORT.md`, rerun them, and recalculate totals from actual execution.
**Branch:** `integration/adaptive-voice` @ `483037a` — 69 uncommitted WIP files preserved untouched; no commits, no pushes, no test edits.

## 1. Environment

| Item | Value |
|---|---|
| Test env | `sim_vision/python/.venv-tts` (reused — the only env carrying the voice/tts/nlu stack: vieneu, librosa, soundfile, websockets, pytest-asyncio) |
| Python | 3.13.9 (arm64 Apple Silicon, macOS 27.0.1) |
| pytest | 9.2.0 |
| Invocation | `.venv-tts/bin/python -m pytest <modules>` from `sim_vision/python` |
| Baseline | `pip freeze` captured before and after every install; **additions only — zero existing packages upgraded, downgraded or removed** |

Anaconda (`/opt/homebrew/anaconda3`, also 3.13.9) was inspected but not used: it carries torch/transformers/matplotlib yet lacks cv2/jiwer/rapidfuzz and the entire voice/tts stack. Left unchanged.

## 2. Packages installed (all at `sim_vision/python/requirements.txt` pins)

| Package | Pin installed | Needed by |
|---|---|---|
| opencv-python-**headless** | 5.0.0.93 | `tests/conftest.py`, `test_detector.py`, `test_protocol.py`, `test_server.py` (headless variant — correct for a CI/test env; no GUI) |
| jiwer | 4.0.0 | `test_eval_g23.py`, `test_analyze_dialogue.py`, `test_eval_stt.py` |
| rapidfuzz | 3.14.6 | `test_nlu_dataset.py` |
| torch | 2.14.1 | `test_train_phobert.py` |
| transformers | 5.20.2 | `test_train_phobert.py` |
| matplotlib | 3.11.2 | `test_analyze_logs.py` |
| statsmodels | 0.15.0 | `nlu/eval_nlu.py:55` lazy `mcnemar_test` import, surfaced only at `test_eval_g23.py` runtime (declared dep; + declared transitive deps formulaic, interface_meta, patsy, wrapt) |

Already at pin, no change: `scikit-learn==1.9.1`, `pytest-asyncio` 1.5.0 (pin 1.4.0 — newer but compatible, pre-existing), pandas 3.1.1 vs pin 3.0.6 (pre-existing drift, deliberately not downgraded). No `ultralytics` — see §4.

Version selection rationale: pins from `requirements.txt`, not latest; Python 3.13 has full wheel support for all of them on arm64 (no source builds). Python-3.14 concerns do not apply — this env is 3.13.9.

## 3. Per-module results

| Module | Deps required | Collected | Passed | Failed | Status |
|---|---|---|---|---|---|
| `tests/nlu/test_eval_g23.py` | jiwer, statsmodels, scikit-learn | 6 | 6 | 0 | PASS |
| `tests/nlu/test_nlu_dataset.py` | rapidfuzz | 25 | 25 | 0 | PASS |
| `tests/nlu/test_train_phobert.py` | torch, transformers | 9 | 9 | 0 | PASS |
| `tests/test_analyze_logs.py` | matplotlib | 4 | 4 | 0 | PASS |
| `tests/test_detector.py` | cv2 | 6 | 6 | 0 | PASS |
| `tests/test_protocol.py` | cv2 | 26 | 26 | 0 | PASS |
| `tests/test_server.py` | cv2 | 4 | 3 | 1 | FAIL — 1 stale-test defect (§4) |
| `tests/voice/test_analyze_dialogue.py` | jiwer | 6 | 6 | 0 | PASS |
| `tests/voice/test_eval_stt.py` | jiwer | 20 | 20 | 0 | PASS |
| **Unblocked subtotal** | | **106** | **105** | **1** | |

**8 of 9 modules fully unblocked and green.** The 9th (`test_server.py`) collects and runs — its single failure is a code/test defect, not an environment gap.

## 4. The `test_server.py` failure — investigated, documented as defect

`test_missing_model_exits_nonzero` calls `main(["--model", tmp/"nope.pt"])` and expects exit code 1. Actual path:

1. `yolo_server.resolve_model_path` unconditionally appends `_REPO_ROOT/models/yolov8n/yolov8n.pt` as final fallback (`detector.py:19–35`).
2. That bundled 6.5 MB model **exists** in the repo (added 22 Oct, likely after the test was written), so `isfile` passes.
3. `main` reaches `YoloDetector(model_path)` → lazy `from ultralytics import YOLO` (`detector.py:70`) → `ModuleNotFoundError`.

**Installing ultralytics was evaluated and rejected**: it would not fix the test — `YOLO()` would load the real bundled model successfully, `main` would proceed into `asyncio.run(_serve_forever(...))`, and the test would **hang** (it has no timeout). The test only passes when no bundled model exists; it is stale against the `resolve_model_path` fallback design. Fix requires a contract decision (e.g. a `--strict` no-fallback mode or updating the test to mock the detector), which is out of scope for a remediation phase.

## 5. Regression totals — recalculated from execution

Full 16-module run (9 unblocked + 7 previously runnable), 2025 run, `.venv-tts`:

| | Count |
|---|---|
| Collected | **316** (verified two ways: progress-character count and per-module `--collect-only` sum) |
| Passed | **313** |
| Failed | **3** |
| Skipped | 0 |

Per-module collection sum: 6+25+16+9+4+6+26+4+19+6+4+20+60+26+33+52 = 316.

The 3 failures — **all stale-test defects against uncommitted adaptive-voice diffs, zero environment errors**:

| Test | Root cause |
|---|---|
| `tests/test_server.py::test_missing_model_exits_nonzero` | `resolve_model_path` bundled-model fallback (§4) — NEW finding surfaced by unblocking this module |
| `tests/nlu/test_nlu_policy.py::test_every_possible_response_is_safe_and_in_map` (line 188) | asserts `texts == set(policy.all_responses())`; the uncommitted `policy.py` diff expanded `all_responses()` into a superset of what `decide()` produces over the test's intent×slot×caution×confidence product — 85 texts generated vs. extras like `'Dạ, mời em đi theo tôi đến phòng 125, tầng 1.'` only in `all_responses()` |
| `tests/nlu/test_nlu_policy.py::test_stt_server_adds_action_target_and_keeps_state` (line 215) | uncommitted `stt_server.py` diff adds `voice`/`speech_hints` to the reply; test still asserts `set(r) == old | {action, target}` |

None are Phase 6 or remediation regressions — remediation added no code changes at all, only packages and this report.

Revalidated per spec: the 7 previously runnable modules rerun (210 tests, same 2 stale fails); all 33 tests in `tests/voice/test_stt_edge_cases.py` green; STT, NLU, Adaptive Voice, Speaker Registry and TTS components all exercised.

## 6. Remaining blockers / notes

- **None of the 9 modules remain environment-blocked.** 8/9 pass fully; `test_server.py` is BLOCKED-as-defect on one stale test pending a code contract decision — not an env issue.
- `ultralytics` intentionally not installed (would hang the failing test, heavyweight, not needed by any other runnable module). Documented rather than worked around.
- `torch`/`transformers`/`statsmodels` are heavyweight but are declared pins and required for collection/runtime of the listed modules — installed only into `.venv-tts`, never globally.
- Pre-existing drift left as-is: pandas 3.1.1 vs pin 3.0.6; pytest-asyncio 1.5.0 vs pin 1.4.0.
- `tests/conftest.py` now imports cleanly (cv2 installed), so `--noconftest` is no longer strictly required for the suite.

## 7. Data & model integrity

- 69 uncommitted WIP files untouched; `git status` file count unchanged before/after.
- No datasets, checkpoints or cloning artifacts modified or deleted.
- All installs confined to `sim_vision/python/.venv-tts`; anaconda and system Python untouched.
- No commits, no pushes.
