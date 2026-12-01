# Research Phases Documentation (`docs/phases/`)

- **Motivation/Background**: Global pipeline milestones require a clean index pointing either to standalone `docs/phases/*.md` documents or to modular track specifications (`docs/progress/audio_data_mining/`, `docs/PROMPT/`, `docs/RL_TRAINING_PLAN.md`).
- **Purpose**: Define the conventions and active/completed phase entry points for repository-wide milestones.
- **Overview Pipeline**: Global milestone docs live here when single-track; multi-track phase docs are cross-linked from here and [docs/OVERVIEW.md](../OVERVIEW.md).
- **Detailed Plan**: §1 Modular & Global Phase Entry Points; §2 Creating a New Phase Document.
- **References**: [docs/README.md](../README.md), [docs/OVERVIEW.md](../OVERVIEW.md), [agents/templates/PHASE_DOC_TEMPLATE.md](../../agents/templates/PHASE_DOC_TEMPLATE.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Current Phase Entry Points Across Tracks](#1-current-phase-entry-points-across-tracks)
- [2. Creating a New Standalone Phase Document](#2-creating-a-new-standalone-phase-document)

---

## 1. Current Phase Entry Points Across Tracks

No standalone global `docs/phases/<N>_*.md` files are used directly yet; active and completed phase specifications live in modular tracks:
- **Audio/STT CRISP-DM (`feat/data`):** [00_CRISP_DM_PLAN_AND_FALLBACK.md](../progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md) (`ACTIVE`), [01_BUSINESS_UNDERSTANDING.md](../progress/audio_data_mining/01_BUSINESS_UNDERSTANDING.md) (`COMPLETED`), [02_DATA_UNDERSTANDING.md](../progress/audio_data_mining/02_DATA_UNDERSTANDING.md) (`COMPLETED`), [03_DATA_CLEANING_PLAN.md](../progress/audio_data_mining/03_DATA_CLEANING_PLAN.md) (`ACTIVE`).
- **Simulation G1–G23:** [godot_robot_yolo_prompt.md](../PROMPT/godot_robot_yolo_prompt.md), [godot_npc_stt_prompt.md](../PROMPT/godot_npc_stt_prompt.md), [nlu_tts_dialogue_prompt.md](../PROMPT/nlu_tts_dialogue_prompt.md) (`COMPLETED`).
- **PPO Navigation RL (Phase 1):** [RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md) (`COMPLETED`); next-gen visual RL tracked in [Vuong.md](../AI-Human-logs/Vuong.md).

---

## 2. Creating a New Standalone Phase Document

1. Copy [agents/templates/PHASE_DOC_TEMPLATE.md](../../agents/templates/PHASE_DOC_TEMPLATE.md) into this directory (`01_DATA_PREP.md`, `02_MODEL_BASELINE.md`, etc.).
2. Populate the 7-field header, `[STATUS: ...]` badge, and link it in [docs/OVERVIEW.md](../OVERVIEW.md) and [docs/MARKDOWN_INDEX.md](../MARKDOWN_INDEX.md).
