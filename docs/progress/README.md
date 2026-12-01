# Session Progress & Status Tracking (`docs/progress/`)

- **Motivation/Background**: Long-running engineering and data-mining work spans multiple sessions; dedicated progress trackers keep findings, blockers, and next actions discoverable across context resets.
- **Purpose**: Index all active and completed progress tracking workspaces under `docs/progress/` and sibling module trackers.
- **Overview Pipeline**: Tracks [audio_data_mining/](audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md) (`feat/data` CRISP-DM Phases I–III) alongside the completed [sim_vision/PROGRESS.md](../../sim_vision/PROGRESS.md) baseline (`G1`–`G23`).
- **Detailed Plan**: §1 Active Trackers; §2 Historical Module Tracker; §3 Progress Tracking Conventions.
- **References**: [docs/README.md](../README.md), [docs/MARKDOWN_INDEX.md](../MARKDOWN_INDEX.md), [agents/templates/PROGRESS_STATUS_TEMPLATE.md](../../agents/templates/PROGRESS_STATUS_TEMPLATE.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Active Audio Data-Mining Track (`audio_data_mining/`)](#1-active-audio-data-mining-track-audio_data_mining)
- [2. Completed Baseline Module Trackers](#2-completed-baseline-module-trackers)
- [3. Rules for Progress Tracking](#3-rules-for-progress-tracking)

---

## 1. Active Audio Data-Mining Track (`audio_data_mining/`)

| Document | CRISP-DM Phase | Status | Link |
| :--- | :--- | :---: | :--- |
| **CRISP-DM Master Plan & Fallback** | Master roadmap & context recovery for `feat/data` | `[STATUS: ACTIVE]` | [00_CRISP_DM_PLAN_AND_FALLBACK.md](audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md) |
| **Phase I — Business Understanding** | Hospital HRI speech KPIs & asymmetric error cost analysis | `[STATUS: COMPLETED]` | [01_BUSINESS_UNDERSTANDING.md](audio_data_mining/01_BUSINESS_UNDERSTANDING.md) |
| **Phase II — Data Understanding** | 1,553-file PyAV + RTX 4060 `PhoASR` audit, skewness & 9 figures | `[STATUS: COMPLETED]` | [02_DATA_UNDERSTANDING.md](audio_data_mining/02_DATA_UNDERSTANDING.md) |
| **Phase III — 7-Layer Cleaning Spec** | `C1`–`C7` container/VAD/loudness/speaker/label cleaning plan | `[STATUS: ACTIVE]` | [03_DATA_CLEANING_PLAN.md](audio_data_mining/03_DATA_CLEANING_PLAN.md) |

---

## 2. Completed Baseline Module Trackers

- [sim_vision/PROGRESS.md](../../sim_vision/PROGRESS.md) — `[STATUS: COMPLETED]` (`G1`–`G23` Godot + YOLO + STT + PhoBERT + VieNeu-TTS checkpoints).

---

## 3. Rules for Progress Tracking

1. Copy [agents/templates/PROGRESS_STATUS_TEMPLATE.md](../../agents/templates/PROGRESS_STATUS_TEMPLATE.md) when opening a new standalone phase tracker.
2. Refresh `Last Updated` (ISO 8601 `±HH:MM`) and link updated files in [docs/MARKDOWN_INDEX.md](../MARKDOWN_INDEX.md).
