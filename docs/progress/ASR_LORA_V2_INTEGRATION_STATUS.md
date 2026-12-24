# ASR_LORA_V2_INTEGRATION_STATUS.md — PhoASR LoRA v2 Integration Status

- **Motivation/Background**: Section 6.10 of the project report flagged that `antigravity` still defaulted `stt_server.py` (`voice/config.py`) to the legacy full fine-tune checkpoint (`models_finetuned/phoasr_small_hospital_best`), while the noise-robust PhoASR LoRA v2 merged runtime (`CUDA FP16`, `max_new_tokens=64`, `use_cache=True`) lived only on branch `feat/asr-v1-integration`.
- **Purpose**: Track selective integration of PhoASR LoRA v2 runtime (`voice/config.py`, `voice/transcriber.py`, `test_stt_server.py`, `scripts/setup/download_phoasr_hospital.py`), Hugging Face public mirror verification (`TDV/PhoASR-whisper-small-hospital-vi`), unit tests, live CUDA FP16 inference verification, and LaTeX/README documentation sync on `antigravity`.
- **Overview Pipeline**: Audit `antigravity..feat/asr-v1-integration` diff -> verify `TDV/PhoASR-whisper-small-hospital-vi` byte-for-byte parity -> selectively port runtime + downloader + test without overwriting newer `escort_lines.py` or `nlu/config.py` -> run `pytest` & live CUDA FP16 transcription -> sync `README.md`, `SETUP_FROM_HF.md`, `latex/chapters/06_stt.tex`, `08_ket_luan.tex`, and recompile `latex/main.pdf`.
- **Detailed Plan**: §1 Status Overview; §2 Chronological Activity Log; §3 Active Blockers & Decisions Needed; §4 Verification Checklist & Immediate Next Step.
- **References**: [`agents/templates/PROGRESS_STATUS_TEMPLATE.md`](../../agents/templates/PROGRESS_STATUS_TEMPLATE.md), [`sim_vision/python/voice/config.py`](../../sim_vision/python/voice/config.py), [`sim_vision/python/voice/transcriber.py`](../../sim_vision/python/voice/transcriber.py), [`scripts/setup/download_phoasr_hospital.py`](../../scripts/setup/download_phoasr_hospital.py), [`latex/chapters/06_stt.tex`](../../latex/chapters/06_stt.tex).
- **Created**: 2026-12-17T16:30:00+07:00
- **Last Updated**: 2026-12-17T16:40:00+07:00

---

## Status Overview

- **Governing Docs**: [`docs/reports/03_ASR_AND_NLU.md`](../reports/03_ASR_AND_NLU.md), [`latex/chapters/06_stt.tex`](../../latex/chapters/06_stt.tex)
- **Current Lifecycle State**: `[STATUS: COMPLETED]`
- **Primary Assignee**: Antigravity Execution Agent + TDV

---

## 1. Chronological Activity Log

- **2026-12-17T16:25:00+07:00**: Audited `antigravity..feat/asr-v1-integration`: confirmed `nlu/config.py` and `voice/escort_lines.py` on `antigravity` already contain newer NLU v2 + `CALL_STAFF` / `emergency` alert logic, whereas `voice/config.py` and `voice/transcriber.py` lacked LoRA v2 merged priority resolution and `CUDA FP16` / `max_new_tokens=64` / `use_cache=True`.
- **2026-12-17T16:28:00+07:00**: Audited public Hugging Face repo `TDV/PhoASR-whisper-small-hospital-vi` via HF API (`blobs=true`): confirmed `private=False` and 8/8 byte-exact parity against local `models/PhoASR-whisper-small-hospital-merged/` (`model.safetensors = 966,995,080` bytes).
- **2026-12-17T16:30:00+07:00**: Selectively ported `sim_vision/python/voice/config.py`, `sim_vision/python/voice/transcriber.py`, `sim_vision/python/tests/voice/test_stt_server.py`, and `scripts/setup/download_phoasr_hospital.py` into `antigravity`.
- **2026-12-17T16:36:22+07:00**: Verified unit tests & live inference:
  - `pytest sim_vision/python/tests/voice/test_stt_server.py tests/test_smoke.py -v` -> **`57 passed in 11.56s`** (including `test_config_resolve_stt_model_id_priority`).
  - Live `PhoWhisperTranscriber()` on Windows CUDA (`torch 2.6.0+cu124`, `transformers 5.20.2`): resolved `STT_MODEL_ID` to `models/PhoASR-whisper-small-hospital-merged`, `DEVICE=cuda`, `DTYPE=torch.float16`, cold-start `INF_MS=2128.4 ms` on natural clip `A_01_n.wav` (`HYP='Ừm chào bạn, ờm cho mình hỏi chỗ ơ đăng ký khám ở đâu vậy?'`).
- **2026-12-17T16:38:00+07:00**: Updated `README.md`, `SETUP_FROM_HF.md`, `latex/chapters/06_stt.tex` (Section 6.10), `latex/chapters/08_ket_luan.tex`, and started 3-pass `xelatex main.tex` rebuild.

---

## 2. Active Blockers & Decisions Needed

- None. Integration complete on `antigravity`.
- Preserved `antigravity`'s `voice/escort_lines.py` and `nlu/config.py`; excluded duplicate eval/viz scripts (`eval_e2e_*.py`, etc.) from `feat/asr-v1-integration`.

---

## 3. Immediate Next Step

- [x] Verify `pytest`, live CUDA `FP16` inference, docs/LaTeX updates, and 3-pass `latex/main.pdf` compilation; ready for user review / commit.
