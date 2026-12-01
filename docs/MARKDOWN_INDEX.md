# Master Markdown Index & Repository Status Registry (`docs/MARKDOWN_INDEX.md`)

- **Motivation/Background**: Across multiple development tracks (`sim_vision/` G1–G23, PPO RL, and `feat/data` Audio/STT curation + `D-080` Medallion reorganization), `.md` specifications, indexes, logs, and archived reports span 10+ top-level directories, making it hard to tell which documents are active vs. finished vs. archived.
- **Purpose**: Provide a single, 100%-complete catalog of all `135` non-ignored `.md` files (plus `11` gitignored local `.md` files), document their updated `MD_CONVENTION.md` lifecycle states, and clearly highlight what remains `[STATUS: ACTIVE]`.
- **Overview Pipeline**: Scanned every `.md` file across the repository via `git check-ignore`, preserved immutable `/agents`, third-party vendor docs, frozen `audio_history/` reports, and concurrent `docs/experiments/` files, backfilled 7-field headers + `[STATUS: ...]` states on 40+ project docs, and generated verified relative links.
- **Detailed Plan**: §1 Executive Status Breakdown & What Is Still `[STATUS: ACTIVE]`; §2 Core Governance, Roadmaps & Domain Guides; §3 Audio / STT Data Mining & Active Experiment Specs; §4 Medallion `/data` & `src/` Package Documentation; §5 Simulation (`sim_vision/`), Prompts & RL Reports; §6 Decision Logs & References; §7 Archived STT Historical Reports (`38`); §8 Immutable Constitution (`/agents`, `22`); §9 Third-Party Vendor & Gitignored Local Files.
- **References**: [docs/OVERVIEW.md](OVERVIEW.md), [docs/PURPOSE.md](PURPOSE.md), [docs/README.md](README.md), [MD_CONVENTION.md](../agents/rules/MD_CONVENTION.md), [Vuong.md](AI-Human-logs/Vuong.md#d-080--tái-cấu-trúc-thư-mục-data-và-srcdatastt-theo-kiến-trúc-domain-first-medallion).
- **Created**: 2026-12-01T08:52:00+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Executive Summary: Status Counts & What Is Still `[STATUS: ACTIVE]`](#1-executive-summary-status-counts--what-is-still-status-active)
- [2. Core Roadmaps, Domain Specs & Docs Infrastructure (`14`)](#2-core-roadmaps-domain-specs--docs-infrastructure-14)
- [3. Audio / STT Data Mining, Curation & Experiment Plans (`8`)](#3-audio--stt-data-mining-curation--experiment-plans-8)
- [4. Medallion `/data` & `src/` Package Documentation (`18`)](#4-medallion-data--src-package-documentation-18)
- [5. Simulation (`sim_vision/`), G1–G23 Prompts & RL Reports (`19`)](#5-simulation-sim_vision-g1g23-prompts--rl-reports-19)
- [6. Decision Logs & Technical References (`9`)](#6-decision-logs--technical-references-9)
- [7. Archived STT Historical Reports (`docs/data_reports/audio_history/`, `38`)](#7-archived-stt-historical-reports-docsdata_reportsaudio_history-38)
- [8. Immutable Agent Constitution (`/agents`, `22`)](#8-immutable-agent-constitution-agents-22)
- [9. Third-Party Model Cards / Licenses (`7`) & Gitignored Local Files (`11`)](#9-third-party-model-cards--licenses-7--gitignored-local-files-11)

---

## 1. Executive Summary: Status Counts & What Is Still `[STATUS: ACTIVE]`

### 1.1 Repository-Wide Lifecycle Breakdown

| Category / Lifecycle State | Count | Scope |
| :--- | :---: | :--- |
| `[STATUS: ACTIVE]` *(incl. `docs/experiments/README.md` Active Index)* | **46** | Open engineering tracks, living roadmaps, active `/data` & `src/` guides, decision logs & canonical references |
| `[STATUS: COMPLETED]` | **21** | Finished milestones: `sim_vision/` G1–G23 (`10`), Prompts G1–G23 (`3`), Phase 1 PPO RL (`2`), CRISP-DM Phase I–II (`2`), NLU/PhoBERT (`2`), `SETUP.md`, `HOW_TO_SETUP_AI_AGENT.md` |
| `[STATUS: SUPERSEDED]` | **1** | `docs/references/ML_PIPELINE_REFERENCE_v3.md` (replaced by `ML_PIPELINE_REFERENCE_v4.md`) |
| `[STATUS: ARCHIVED]` | **38** | `docs/data_reports/audio_history/README.md` + `37` historical pre-`D-080` STT reports |
| Immutable Constitution (`/agents`) | **22** | Constitutional rules & templates (`agents/README.md`, `rules/*`, `templates/*`) |
| Third-Party Vendor Model Cards / Licenses | **7** | `models/*/README.md` (`6`) + `sim_vision/godot/addons/gut/LICENSE.md` (`1`) |
| **Non-Ignored Repository Subtotal** | **135** | **100% indexed in §2–§9 below** |
| Gitignored Local Cache & Run `.md`s | **11** | `.pytest_cache` (`2`), local HF `tts_cache` card (`1`), historical `experiments/runs/*/README.md` (`8`) |
| **Total `.md` Files on Disk** | **146** | Verified via `git check-ignore` |

### 1.2 Which Parts of the Project Are Still `[STATUS: ACTIVE]`?

Among the **46 `[STATUS: ACTIVE]` documents**, only **three engineering workstreams** have open implementation/training work left:

1. **Track 3 — Audio / STT 7-Layer Cleaning, Human Label Review & `PhoASR-whisper-small` Fine-Tuning (Primary Focus on `feat/data`):**
   - **Open work:** Decode the `179` pending raw recordings (`B7`, `B8`, `M50`, `F50`) via PyAV; run `C1`–`C7` audio & manifest repairs (VAD collar trim, capped `-23 dBFS` loudness normalization, deterministic `KID -> K` / `T*` / `Mơ Nướng -> T*` / `B8_09r -> B_08` fixes); execute the discrepancy HTML review for ~`445` mismatched utterances + `Val`/`Test`; populate human-verified Gold splits; and run `EXP-01..EXP-05`.
   - **Active docs:** [AUDIO_DATA_STATE_SUMMARY.md](AUDIO_DATA_STATE_SUMMARY.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md), [03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md).
2. **Track 2 — Pure Visual-Search Navigation RL (`feat/pure-visual-rl`):**
   - **Open work:** Next-generation camera-only visual-search RL policy replacing privileged oracle coordinates (`hospital_env_vision.py`, `train_visual_rl.py`), while Phase 1 surrogate/oracle PPO (`RL_TRAINING_PLAN.md`, `D-032`, `D-035`) is complete.
   - **Active docs:** [docs/OVERVIEW.md](OVERVIEW.md), [Vuong.md](AI-Human-logs/Vuong.md#d-044--grill-me-interview-record-pure-visual-search-rl-architecture-and-new-training-branch).
3. **Track 4 — End-to-End Cleaned ASR -> `vi_number_norm` -> PhoBERT NLU Cascade (`EXP-05`):**
   - **Open work:** Re-evaluate the `G18`–`G22` NLU + TTS hospital dialogue cascade once Track 3 produces the fine-tuned `PhoASR-whisper-small` checkpoint.
   - **Active docs:** [docs/OVERVIEW.md](OVERVIEW.md), [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md).

*(The remaining `[STATUS: ACTIVE]` `.md` files are standing living artifacts: roadmaps & subsystem indexes (`11`), Medallion `/data` & `src/` layer guides (`17`), canonical domain docs (`4`: `kich_ban_thu_am.md`, `guide.md`, `Đề cương...md`, `CREDITS.md`), decision logs (`4`), and canonical technical/SOP references (`4`).)*

---

## 2. Core Roadmaps, Domain Specs & Docs Infrastructure (`14`)

| File | Lifecycle Status | Last Updated | Purpose / Notes |
| :--- | :---: | :--- | :--- |
| [README.md](../README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Root repository entry point & quick navigation |
| [SETUP.md](../SETUP.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Template bootstrap guide (already instantiated for project) |
| [docs/README.md](README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Master index for `/docs` directory |
| [docs/MARKDOWN_INDEX.md](MARKDOWN_INDEX.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | This catalog: complete registry & status breakdown of all repo `.md` files |
| [docs/OVERVIEW.md](OVERVIEW.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Living 4-track project roadmap (Sim_Vision, RL, Audio/STT, NLU/TTS) |
| [docs/PURPOSE.md](PURPOSE.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Canonical project brief, target users & scope boundaries |
| [docs/guide.md](guide.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Offline environment & simulation run manual |
| [docs/kich_ban_thu_am.md](kich_ban_thu_am.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Canonical patient speech prompts & intent table (`parse_annotations.py` source) |
| [docs/Đề cương đồ án Robot trợ lý dẫn đường bệnh viện.md](Đề cương đồ án Robot trợ lý dẫn đường bệnh viện.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Original Vietnamese graduation project proposal |
| [docs/phases/README.md](phases/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Research phases entry-point index |
| [docs/progress/README.md](progress/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Session progress & CRISP-DM tracker index |
| [docs/bugs/README.md](bugs/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Defect & post-mortem index |
| [docs/shared/HANDOFF_TEMPLATE.md](shared/HANDOFF_TEMPLATE.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Inter-agent task handoff specification template |
| [docs/shared/HOW_TO_SETUP_AI_AGENT.md](shared/HOW_TO_SETUP_AI_AGENT.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | 10-step AI agent onboarding SOP (completed setup) |

---

## 3. Audio / STT Data Mining, Curation & Experiment Plans (`8`)

| File | Lifecycle Status | Last Updated | Purpose / Notes |
| :--- | :---: | :--- | :--- |
| [docs/AUDIO_DATA_STATE_SUMMARY.md](AUDIO_DATA_STATE_SUMMARY.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:42:00+07:00` | Authoritative `feat/data` Medallion inventory & 6 audio-label error classes |
| [docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Single-file HTML human transcript audit & JSON export architecture |
| [docs/progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md](progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:42:00+07:00` | CRISP-DM master plan & context-recovery tracker (Phases I–VI) |
| [docs/progress/audio_data_mining/01_BUSINESS_UNDERSTANDING.md](progress/audio_data_mining/01_BUSINESS_UNDERSTANDING.md) | `[STATUS: COMPLETED]` | `2026-12-01T07:45:00+07:00` | Phase I: Hospital speech KPIs, asymmetric error costs & acceptance targets |
| [docs/progress/audio_data_mining/02_DATA_UNDERSTANDING.md](progress/audio_data_mining/02_DATA_UNDERSTANDING.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:42:00+07:00` | Phase II: 1,553-file PyAV + RTX 4060 `PhoASR` audit, skewness & 9 plots |
| [docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:42:00+07:00` | Phase III spec: 7-layer cleaning plan (`C1`–`C7`) ready for execution |
| [docs/experiments/README.md](experiments/README.md) | `Active Index (`[STATUS: ACTIVE]`)` | `2026-12-01T06:54:00+07:00` | Experiment index (lists `PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md` & `EXP-01..05`) |
| [docs/experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md) | `[STATUS: ACTIVE]` | `2026-12-01T06:53:00+07:00` | DL-assisted label audit (Whisper + Zipformer jury) & LoRA fine-tune plan |

---

## 4. Medallion `/data` & `src/` Package Documentation (`18`)

| File | Lifecycle Status | Last Updated | Purpose / Notes |
| :--- | :---: | :--- | :--- |
| [data/README.md](../data/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | Domain-First Medallion `/data` entry guide (`D-080`) |
| [data/audio/README.md](../data/audio/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | 5-tier Audio Medallion overview (`bronze`, `silver`, `gold`, `quarantine`, `artifacts`) |
| [data/audio/bronze/README.md](../data/audio/bronze/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | Immutable raw audio (`1,466` real + `7` synthetic + `17` zips) |
| [data/audio/silver/README.md](../data/audio/silver/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | 16 kHz mono WAVs (`1,287` real + `7` synthetic) & `8` NFC-normalized manifests |
| [data/audio/gold/README.md](../data/audio/gold/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | Script annotations (`180`) & human-verified splits (`0` rows until Phase III audit) |
| [data/audio/quarantine/README.md](../data/audio/quarantine/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | Isolated `F30_05` (`72` files), `Nu_C` duplicates (`20` files) & `excluded/metadata.csv` |
| [data/audio/artifacts/README.md](../data/audio/artifacts/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | Historical benchmark predictions, triage queues & gitignored `tts_cache/` |
| [data/nlu/README.md](../data/nlu/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | NLU data policy (`seed.csv`, `stats.md` tracked; synthetic expansions gitignored) |
| [data/nlu/stats.md](../data/nlu/stats.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Milestone G18 NLU dataset split & leak-removal summary |
| [data/external/README.md](../data/external/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | Local-only non-Git backups (holds gitignored `legacy_local_backup_20261130/`) |
| [src/README.md](../src/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Core `src/` Separation-of-Concerns package overview |
| [src/data/README.md](../src/data/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | `src/data/` pipeline layer guide linking to `src/data/stt/` & `/data` |
| [src/data/stt/README.md](../src/data/stt/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:40:00+07:00` | Pure-Python STT tools guide (`validate_dataset.py`, `review_tool.py`) |
| [src/models/README.md](../src/models/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | `src/models/` model-builder contract |
| [src/training/README.md](../src/training/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | `src/training/` script-only training contract |
| [src/eval/README.md](../src/eval/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | `src/eval/` offline evaluation contract |
| [src/experiments/README.md](../src/experiments/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | `src/experiments/` orchestration CLI guide |
| [src/utils/README.md](../src/utils/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | `src/utils/` shared logging & checkpoint helpers |

---

## 5. Simulation (`sim_vision/`), G1–G23 Prompts & RL Reports (`19`)

| File | Lifecycle Status | Last Updated | Purpose / Notes |
| :--- | :---: | :--- | :--- |
| [docs/RL_TRAINING_PLAN.md](RL_TRAINING_PLAN.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Phase 1 hierarchical surrogate/oracle PPO training plan (next-gen visual RL in `D-044`) |
| [docs/PROMPT/godot_robot_yolo_prompt.md](PROMPT/godot_robot_yolo_prompt.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Milestone G1–G10 Godot + YOLOv8n prompt specification |
| [docs/PROMPT/godot_npc_stt_prompt.md](PROMPT/godot_npc_stt_prompt.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Milestone G11–G17 NPC dialogue + PhoWhisper STT prompt specification |
| [docs/PROMPT/nlu_tts_dialogue_prompt.md](PROMPT/nlu_tts_dialogue_prompt.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Milestone G18–G23 PhoBERT NLU + VieNeu-TTS prompt specification |
| [sim_vision/README.md](../sim_vision/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | `sim_vision/` setup, WebSocket servers & GUT/pytest run guide |
| [sim_vision/PROGRESS.md](../sim_vision/PROGRESS.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Milestone G1–G23 verification log (GUT & pytest metrics) |
| [sim_vision/ASSUMPTIONS.md](../sim_vision/ASSUMPTIONS.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Logged engineering assumptions `[G1]`–`[G23]` |
| [sim_vision/godot/assets/CREDITS.md](../sim_vision/godot/assets/CREDITS.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | CC0 / MIT licenses & attribution for Godot 3D assets |
| [sim_vision/reports/dialogue_summary.md](../sim_vision/reports/dialogue_summary.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G17 simulated NPC dialogue batch evaluation |
| [sim_vision/reports/e2e_summary.md](../sim_vision/reports/e2e_summary.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G23 end-to-end `STT -> PhoBERT -> Policy -> TTS` benchmark |
| [sim_vision/reports/nlu_compare.md](../sim_vision/reports/nlu_compare.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G23 statistical comparison: Rule NLU (G14) vs PhoBERT (G20) |
| [sim_vision/reports/robot_responses.md](../sim_vision/reports/robot_responses.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G20 complete safe Vietnamese robot response template catalog |
| [sim_vision/reports/stt_summary.md](../sim_vision/reports/stt_summary.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G13 baseline PhoWhisper WER vs noise/distance |
| [sim_vision/reports/stt_trace_notes.md](../sim_vision/reports/stt_trace_notes.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G13.3 manual STT error inspection notes |
| [sim_vision/reports/tts_roundtrip.md](../sim_vision/reports/tts_roundtrip.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G22/G23 VieNeu-TTS round-trip intelligibility report (`2.2%` WER) |
| [sim_vision/reports/voices/index.md](../sim_vision/reports/voices/index.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G21 cloned/selected offline VieNeu-TTS voice inventory |
| [models_finetuned/phobert-intent/train_report.md](../models_finetuned/phobert-intent/train_report.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | G19 PhoBERT-base-v2 20-intent fine-tuning report |
| [experiments/results/README.md](../experiments/results/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Consolidated `experiments/results/` 5W1H index |
| [experiments/results/rl_hospital/evaluation_report.md](../experiments/results/rl_hospital/evaluation_report.md) | `[STATUS: COMPLETED]` | `2026-12-01T08:52:00+07:00` | Floor-1 curriculum PPO 10-shift evaluation report |

---

## 6. Decision Logs & Technical References (`9`)

| File | Lifecycle Status | Last Updated | Purpose / Notes |
| :--- | :---: | :--- | :--- |
| [docs/AI-Human-logs/Vuong.md](AI-Human-logs/Vuong.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Attributable decision log (`D-001`–`D-044`, `D-080` Medallion reorg & `D-044` pure visual RL) |
| [docs/AI-Human-logs/Manh.md](AI-Human-logs/Manh.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Attributable decision log (`D-032` NavGrid, main entrance & strongest PPO) |
| [docs/AI-Human-logs/Tuan.md](AI-Human-logs/Tuan.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Attributable decision log (`D-016`–`D-022` camera/ceiling visibility fixes) |
| [docs/AI-Human-logs/Uyen.md](AI-Human-logs/Uyen.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Initialized attributable decision log (no entries recorded yet) |
| [docs/references/README.md](references/README.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Subsystem index for canonical technical references |
| [docs/references/GIT_AND_RELEASE_BEST_PRACTICES.md](references/GIT_AND_RELEASE_BEST_PRACTICES.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Git commit & mandatory human-approval push SOP |
| [docs/references/OPTUNA_DB_GUIDE.md](references/OPTUNA_DB_GUIDE.md) | `[STATUS: ACTIVE]` | `2026-12-01T08:52:00+07:00` | Optuna SQLite persistence & study inspection guide |
| [docs/references/ML_PIPELINE_REFERENCE_v4.md](references/ML_PIPELINE_REFERENCE_v4.md) | `[STATUS: ACTIVE]` | `2026-09-30T11:53:48+07:00` | Active 7-phase Data Mining & ML pipeline standard (PyTorch + HF/ASR) |
| [docs/references/ML_PIPELINE_REFERENCE_v3.md](references/ML_PIPELINE_REFERENCE_v3.md) | `[STATUS: SUPERSEDED]` | `2026-12-01T08:52:00+07:00` | Legacy 18-step guide superseded by `ML_PIPELINE_REFERENCE_v4.md` |

---

## 7. Archived STT Historical Reports (`docs/data_reports/audio_history/`, `38`)

| File | Lifecycle Status | Last Updated | Purpose / Notes |
| :--- | :---: | :--- | :--- |
| [docs/data_reports/audio_history/README.md](data_reports/audio_history/README.md) | `[STATUS: ARCHIVED]` | `2026-12-01T08:40:00+07:00` | Master archive index cataloging all `37` historical STT reports moved in `D-080` |
| [docs/data_reports/audio_history/ARIADNE_BATCH_LOCAL_IMPORT_REPORT.md](data_reports/audio_history/ARIADNE_BATCH_LOCAL_IMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/ARIADNE_INTEGRATION_TEST_REPORT.md](data_reports/audio_history/ARIADNE_INTEGRATION_TEST_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/AUTO_REVIEW_IMPLEMENTATION_REPORT.md](data_reports/audio_history/AUTO_REVIEW_IMPLEMENTATION_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/DATASET_DOWNLOAD_GUIDE.md](data_reports/audio_history/DATASET_DOWNLOAD_GUIDE.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/DATASET_INVENTORY.md](data_reports/audio_history/DATASET_INVENTORY.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/F30_B1_B4_LOCAL_IMPORT_REPORT.md](data_reports/audio_history/F30_B1_B4_LOCAL_IMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/F30_BATCH_RENAMING_AND_EXTRACTION_AUDIT.md](data_reports/audio_history/F30_BATCH_RENAMING_AND_EXTRACTION_AUDIT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/GITHUB_DATA_BRANCH_REPORT.md](data_reports/audio_history/GITHUB_DATA_BRANCH_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/GROUND_TRUTH_VERIFICATION_REPORT.md](data_reports/audio_history/GROUND_TRUTH_VERIFICATION_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/HA_LE_DATA_IMPORT_REPORT.md](data_reports/audio_history/HA_LE_DATA_IMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LEGACY_FINETUNING_WORKSPACE_README.md](data_reports/audio_history/LEGACY_FINETUNING_WORKSPACE_README.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_F30_03_LOCAL_IMPORT_REPORT.md](data_reports/audio_history/LE_HA_F30_03_LOCAL_IMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_F30_04_REIMPORT_REPORT.md](data_reports/audio_history/LE_HA_F30_04_REIMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_FEMALE_20_ARCHIVE_EXTRACTION_REPORT.md](data_reports/audio_history/LE_HA_FEMALE_20_ARCHIVE_EXTRACTION_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_FEMALE_20_CLEANUP_RENAME_REPORT.md](data_reports/audio_history/LE_HA_FEMALE_20_CLEANUP_RENAME_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_FEMALE_20_NEW_ARCHIVES_IMPORT_REPORT.md](data_reports/audio_history/LE_HA_FEMALE_20_NEW_ARCHIVES_IMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_FEMALE_20_REMOVE_B6_REPORT.md](data_reports/audio_history/LE_HA_FEMALE_20_REMOVE_B6_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_FEMALE_30_ARCHIVE_EXTRACTION_REPORT.md](data_reports/audio_history/LE_HA_FEMALE_30_ARCHIVE_EXTRACTION_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_FEMALE_30_CLEANUP_RENAME_REPORT.md](data_reports/audio_history/LE_HA_FEMALE_30_CLEANUP_RENAME_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_FEMALE_30_F30_05_REIMPORT_REPORT.md](data_reports/audio_history/LE_HA_FEMALE_30_F30_05_REIMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_FEMALE_F30_REIMPORT_REPORT.md](data_reports/audio_history/LE_HA_FEMALE_F30_REIMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/LE_HA_U50_IMPORT_REPORT.md](data_reports/audio_history/LE_HA_U50_IMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/NATURAL_SPEECH_GT_REPORT.md](data_reports/audio_history/NATURAL_SPEECH_GT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/REPORT_DATA_20261101.md](data_reports/audio_history/REPORT_DATA_20261101.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/REVIEW_TOOL_SMOKE_TEST.md](data_reports/audio_history/REVIEW_TOOL_SMOKE_TEST.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/SCRIPT_MAPPING_AUDIT.md](data_reports/audio_history/SCRIPT_MAPPING_AUDIT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_DATASET_TRIAGE_REPORT.md](data_reports/audio_history/STT_DATASET_TRIAGE_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_DATA_DOWNLOAD_REPORT.md](data_reports/audio_history/STT_DATA_DOWNLOAD_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_DATA_REORGANIZATION_REPORT.md](data_reports/audio_history/STT_DATA_REORGANIZATION_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_FINETUNING_READINESS_REPORT.md](data_reports/audio_history/STT_FINETUNING_READINESS_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_GOOGLE_DRIVE_ACCESS_REPORT.md](data_reports/audio_history/STT_GOOGLE_DRIVE_ACCESS_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_HUMAN_ANNOTATION_PILOT_SETUP.md](data_reports/audio_history/STT_HUMAN_ANNOTATION_PILOT_SETUP.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_HUMAN_REVIEW_QUEUE_REPORT.md](data_reports/audio_history/STT_HUMAN_REVIEW_QUEUE_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_NAM_U20_IMPORT_REPORT.md](data_reports/audio_history/STT_NAM_U20_IMPORT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/STT_QUALITY_AUDIT_REPORT.md](data_reports/audio_history/STT_QUALITY_AUDIT_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/VOICE_GROUP_COVERAGE_AUDIT.md](data_reports/audio_history/VOICE_GROUP_COVERAGE_AUDIT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |
| [docs/data_reports/audio_history/WORKSPACE_SETUP_REPORT.md](data_reports/audio_history/WORKSPACE_SETUP_REPORT.md) | `[STATUS: ARCHIVED]` | `—` | Historical pre-`D-080` STT import, audit, or triage report (frozen) |

---

## 8. Immutable Agent Constitution (`/agents`, `22`)

| File | Lifecycle Status | Last Updated | Purpose / Notes |
| :--- | :---: | :--- | :--- |
| [agents/README.md](../agents/README.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/AGENT_AI.md](../agents/rules/AGENT_AI.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/CODEBASE_AUDIT.md](../agents/rules/CODEBASE_AUDIT.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T21:15:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/COMMIT_CONVENTION.md](../agents/rules/COMMIT_CONVENTION.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-08T11:05:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/FOLDER_STRUCTURE.md](../agents/rules/FOLDER_STRUCTURE.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T21:15:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/LOGGING_CHECKPOINT_RULES.md](../agents/rules/LOGGING_CHECKPOINT_RULES.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/MD_CONVENTION.md](../agents/rules/MD_CONVENTION.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/NAMING_CONVENTION.md](../agents/rules/NAMING_CONVENTION.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/NOTEBOOK_HEADER_CONVENTION.md](../agents/rules/NOTEBOOK_HEADER_CONVENTION.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/PYTORCH_FRAMEWORK_RULES.md](../agents/rules/PYTORCH_FRAMEWORK_RULES.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/rules/RESULTS_REPORTING.md](../agents/rules/RESULTS_REPORTING.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/BUG_TEMPLATE.md](../agents/templates/BUG_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `YYYY-MM-DDTHH:MM:SS±HH:MM` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/CODEBASE_AUDIT_TEMPLATE.md](../agents/templates/CODEBASE_AUDIT_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `YYYY-MM-DDTHH:MM:SS±HH:MM` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md](../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T21:15:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/DECISION_LOG_TEMPLATE.md](../agents/templates/DECISION_LOG_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `2026-10-20T06:27:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/EXPERIMENT_TEMPLATE.md](../agents/templates/EXPERIMENT_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `YYYY-MM-DDTHH:MM:SS±HH:MM` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/MULTI_MD_TO_HTML_REPORT_SKILL_TEMPLATE.md](../agents/templates/MULTI_MD_TO_HTML_REPORT_SKILL_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-19T12:35:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/PHASE_DOC_TEMPLATE.md](../agents/templates/PHASE_DOC_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `YYYY-MM-DDTHH:MM:SS±HH:MM` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/PROGRESS_STATUS_TEMPLATE.md](../agents/templates/PROGRESS_STATUS_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `YYYY-MM-DDTHH:MM:SS±HH:MM` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/PROJECT_ROADMAP_TEMPLATE.md](../agents/templates/PROJECT_ROADMAP_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `YYYY-MM-DDTHH:MM:SS±HH:MM` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/REFERENCE_TEMPLATE.md](../agents/templates/REFERENCE_TEMPLATE.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T21:05:00+07:00` | Immutable constitutional rule or template (`/agents`) |
| [agents/templates/SMOKE_TEST_CHECKLIST.md](../agents/templates/SMOKE_TEST_CHECKLIST.md) | `Constitutional Rule/Template (Immutable)` | `2026-09-06T20:55:00+07:00` | Immutable constitutional rule or template (`/agents`) |

---

## 9. Third-Party Model Cards / Licenses (`7`) & Gitignored Local Files (`11`)

### 9.1 Non-Ignored Third-Party Model Cards & Licenses (`7`)

| File | Lifecycle Status | Last Updated | Purpose / Notes |
| :--- | :---: | :--- | :--- |
| [models/MOSS-Audio-Tokenizer-Nano/README.md](../models/MOSS-Audio-Tokenizer-Nano/README.md) | `Third-Party Model Card / License` | `—` | Third-party model card (`MOSS-Audio-Tokenizer-Nano`) |
| [models/MOSS-Audio-Tokenizer-Nano-ONNX/README.md](../models/MOSS-Audio-Tokenizer-Nano-ONNX/README.md) | `Third-Party Model Card / License` | `—` | Third-party model card (`MOSS-Audio-Tokenizer-Nano-ONNX`) |
| [models/PhoASR-whisper-small/README.md](../models/PhoASR-whisper-small/README.md) | `Third-Party Model Card / License` | `—` | Third-party model card (`PhoASR-whisper-small`) |
| [models/PhoBert-base-v2/README.md](../models/PhoBert-base-v2/README.md) | `Third-Party Model Card / License` | `—` | Third-party model card (`PhoBert-base-v2`) |
| [models/Vie-neu-v3-turbo/README.md](../models/Vie-neu-v3-turbo/README.md) | `Third-Party Model Card / License` | `—` | Third-party model card (`Vie-neu-v3-turbo`) |
| [models/yolov8n/README.md](../models/yolov8n/README.md) | `Third-Party Model Card / License` | `—` | Third-party model card (`yolov8n`) |
| [sim_vision/godot/addons/gut/LICENSE.md](../sim_vision/godot/addons/gut/LICENSE.md) | `Third-Party Model Card / License` | `—` | GUT Godot test plugin license (MIT) |

### 9.2 Gitignored Local Cache & Run Summaries (`11`)

Excluded by `.gitignore` (not part of versioned documentation; listed for completeness):

- `.pytest_cache/README.md` *(gitignored)*
- `data/audio/artifacts/tts_cache/hf_hub/models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX/snapshots/local/README.md` *(gitignored)*
- `experiments/runs/20261024_143327_PPOHospital-solo-1000ep/README.md` *(gitignored)*
- `experiments/runs/20261024_143453_PPOHospital-solo-1000ep/README.md` *(gitignored)*
- `experiments/runs/20261024_200654_PPOHospital-solo-patient/README.md` *(gitignored)*
- `experiments/runs/20261026_184625_PPOHospital-full-patient/README.md` *(gitignored)*
- `experiments/runs/20261026_214112_PPOHospital-full-patient/README.md` *(gitignored)*
- `experiments/runs/20261026_214227_PPOHospital-full-patient/README.md` *(gitignored)*
- `experiments/runs/20261027_183313_PPOHospital-3floor-escort-2k/README.md` *(gitignored)*
- `experiments/runs/20261027_183421_PPOHospital-3floor-escort-2k/README.md` *(gitignored)*
- `sim_vision/python/.pytest_cache/README.md` *(gitignored)*
