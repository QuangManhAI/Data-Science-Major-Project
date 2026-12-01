# Living Project Overview & Multi-Track Roadmap (`docs/OVERVIEW.md`)

- **Motivation/Background**: The repository spans multiple active engineering tracks—Godot 3D hospital simulation (`sim_vision/`), PPO navigation RL, Domain-First Medallion Vietnamese speech curation (`feat/data`), and PhoBERT/VieNeu NLU–TTS dialogue—so an accurate multi-track overview is essential to see what is finished vs. what remains active.
- **Purpose**: Provide the live central roadmap linking every active and completed project track, dataset tier, experiment specification, and decision record across the repository.
- **Overview Pipeline**: Consolidates status from [docs/PURPOSE.md](PURPOSE.md), [sim_vision/PROGRESS.md](../sim_vision/PROGRESS.md), [RL_TRAINING_PLAN.md](RL_TRAINING_PLAN.md), [AUDIO_DATA_STATE_SUMMARY.md](AUDIO_DATA_STATE_SUMMARY.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md), and [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md).
- **Detailed Plan**: §1 Project Summary & Active Primary Focus; §2 Four-Track Status Matrix; §3 Track Details & Key Deliverables; §4 Cross-Track Pitfalls & Constraints.
- **References**: [docs/PURPOSE.md](PURPOSE.md), [docs/README.md](README.md), [docs/MARKDOWN_INDEX.md](MARKDOWN_INDEX.md), [data/README.md](../data/README.md), [src/README.md](../src/README.md), [docs/AI-Human-logs/Vuong.md](AI-Human-logs/Vuong.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Project Summary & Current Active Focus](#1-project-summary--current-active-focus)
- [2. Four-Track Status Matrix](#2-four-track-status-matrix)
- [3. Detailed Track Breakdown](#3-detailed-track-breakdown)
- [4. Known Constraints & Cross-Track Pitfalls](#4-known-constraints--cross-track-pitfalls)

---

## 1. Project Summary & Current Active Focus

- **Project:** Hospital Helper Robot — Simulated Autonomous Navigation, Visual Perception & Vietnamese Spoken Dialogue ([docs/PURPOSE.md](PURPOSE.md)).
- **Current Primary Focus (on branch `feat/data`):** Resolving raw audio–label mismatches, codec/truncation/loudness defects, and speaker/prompt leakage before fine-tuning `PhoASR-whisper-small` (`Track 3`), while preserving the Medallion data architecture established in `D-080`.
- **Full Documentation Registry:** See [docs/MARKDOWN_INDEX.md](MARKDOWN_INDEX.md) for the complete status-tagged index of all `135` visible `.md` files (`145` total incl. gitignored cache/run logs).

---

## 2. Four-Track Status Matrix

| Track | Scope & Subsystems | Overall State | Active / Next Deliverables | Primary References |
| :--- | :--- | :---: | :--- | :--- |
| **Track 1 — Godot `sim_vision/` Baseline (G1–G23)** | Godot 4.7 room + `YOLOv8n` + `STT` + rule/`PhoBERT` NLU + `VieNeu-TTS` | **`COMPLETED`** | Maintained as verified integration baseline (`G1`–`G23`) | [sim_vision/PROGRESS.md](../sim_vision/PROGRESS.md), [docs/guide.md](guide.md), [sim_vision/README.md](../sim_vision/README.md) |
| **Track 2 — Multi-Floor Hospital Navigation RL** | Phase 1 surrogate/oracle PPO (`COMPLETED`); Pure Visual-Search RL `D-044` (`ACTIVE`) | **`ACTIVE`** *(Next-gen branch `feat/pure-visual-rl`)* | Sensorimotor camera-only RL without privileged patient coordinates | [RL_TRAINING_PLAN.md](RL_TRAINING_PLAN.md), [evaluation_report.md](../experiments/results/rl_hospital/evaluation_report.md), [Vuong.md](AI-Human-logs/Vuong.md#d-044--grill-me-interview-record-pure-visual-search-rl-architecture-and-new-training-branch) |
| **Track 3 — Audio / STT Medallion Curation & Fine-Tuning (`feat/data`)** | Medallion `/data/audio/` (`D-080` done) + CRISP-DM Phase I–II (`done`) -> Phase III Cleaning + HTML Audit + LoRA Fine-Tune (`ACTIVE`) | **`ACTIVE`** *(Current Primary Focus)* | `C1`–`C7` 7-layer cleaning, `445`-clip discrepancy HTML review, `EXP-01..EXP-05` | [00_CRISP_DM_PLAN_AND_FALLBACK.md](progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md), [03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md) |
| **Track 4 — Vietnamese NLU & TTS Dialogue** | `G18` dataset, `PhoBERT-base-v2`, `VieNeu-TTS v3` (`COMPLETED`); End-to-End cleaned STT cascade (`ACTIVE`) | **`ACTIVE`** *(Downstream of Track 3)* | `EXP-05`: Cleaned ASR -> `vi_number_norm` -> `phobert-intent` cascade eval | [data/nlu/README.md](../data/nlu/README.md), [train_report.md](../models_finetuned/phobert-intent/train_report.md), [nlu_compare.md](../sim_vision/reports/nlu_compare.md) |

---

## 3. Detailed Track Breakdown

1. **Track 1 (`sim_vision/` G1–G23 — `COMPLETED`):**
   - Specifications ([godot_robot_yolo_prompt.md](PROMPT/godot_robot_yolo_prompt.md), [godot_npc_stt_prompt.md](PROMPT/godot_npc_stt_prompt.md), [nlu_tts_dialogue_prompt.md](PROMPT/nlu_tts_dialogue_prompt.md)), assumptions ([sim_vision/ASSUMPTIONS.md](../sim_vision/ASSUMPTIONS.md)), and `8` evaluation reports under `sim_vision/reports/` are complete and verified.
2. **Track 2 (Hospital Navigation RL — Surrogate `COMPLETED` / Pure Visual `ACTIVE`):**
   - Phase 1 PPO ([RL_TRAINING_PLAN.md](RL_TRAINING_PLAN.md), [Manh.md](AI-Human-logs/Manh.md)) reached `0.0%` stuck shifts and `4.02` tasks/shift across `1,000` seeds.
   - Pure Visual-Search RL architecture (`D-044` in [Vuong.md](AI-Human-logs/Vuong.md)) remains an open active workstream on `feat/pure-visual-rl`.
3. **Track 3 (Audio/STT Medallion & CRISP-DM — `ACTIVE` Primary Focus):**
   - **Done:** Medallion reorganization (`D-080`) into [data/audio/](../data/audio/README.md) (`bronze`, `silver`, `gold`, `quarantine`, `artifacts`), `0` errors in [validate_dataset.py](../src/data/stt/validate_dataset.py), CRISP-DM Phase I ([01_BUSINESS_UNDERSTANDING.md](progress/audio_data_mining/01_BUSINESS_UNDERSTANDING.md)) and Phase II EDA ([02_DATA_UNDERSTANDING.md](progress/audio_data_mining/02_DATA_UNDERSTANDING.md), [02_data_understanding_eda.ipynb](progress/audio_data_mining/02_data_understanding_eda.ipynb)).
   - **Active Now:** Execute `C1`–`C7` cleaning ([03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md)), audit discrepant transcripts via [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md) and [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md), populate human-verified Gold splits, and run `EXP-01..EXP-05`.
4. **Track 4 (Vietnamese NLU & TTS — Baseline `COMPLETED` / Cascade `ACTIVE`):**
   - Baseline `G18`–`G23` reports ([stats.md](../data/nlu/stats.md), [tts_roundtrip.md](../sim_vision/reports/tts_roundtrip.md)) are complete; end-to-end validation with fine-tuned `PhoASR` stays `[ACTIVE]` pending Track 3 outputs.

---

## 4. Known Constraints & Cross-Track Pitfalls

- **Windows Python Environment:** Always use `.\.venv\Scripts\python.exe` (CUDA `torch 2.6.0+cu124` + `av`); system Python lacks CUDA, and `ffmpeg` CLI is not on PATH (use PyAV packet-tolerant decoding).
- **Audio Quarantine & Clone Rules:** `F30_05` (`withdrawn_subject`) and `Nu_C01..10` (`duplicate_alias`) in [data/audio/quarantine/](../data/audio/quarantine/README.md) are permanently barred from training/eval; `synthetic_voice/giong_clone/` (`7` clips) may only augment `Train`, never `Validation`/`Test`.
- **Single-Run Script Discipline:** Training runs must be script-driven per [LOGGING_CHECKPOINT_RULES.md](../agents/rules/LOGGING_CHECKPOINT_RULES.md) and [PYTORCH_FRAMEWORK_RULES.md](../agents/rules/PYTORCH_FRAMEWORK_RULES.md).
