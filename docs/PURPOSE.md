# Project Purpose & Requirements (`docs/PURPOSE.md`)

- **Motivation/Background**: Older adults, visually impaired visitors, wheelchair users, and visitors unfamiliar with touchscreen kiosks frequently struggle to navigate multi-floor hospital layouts and queue counters, placing repetitive wayfinding load on front-desk medical staff.
- **Purpose**: Define the canonical project brief, scope boundaries, target users, and cross-modal success criteria for the **Vietnamese Hospital Helper Navigation Robot** (simulation-verified autonomy + Vietnamese speech dialogue).
- **Overview Pipeline**: Grounded in [Đề cương đồ án Robot trợ lý dẫn đường bệnh viện.md](%C4%90%E1%BB%81%20c%C6%B0%C6%A1ng%20%C4%91%E1%BB%93%20%C3%A1n%20Robot%20tr%E1%BB%A3%20l%C3%BD%20d%E1%BA%ABn%20%C4%91%C6%B0%E1%BB%9Dng%20b%E1%BB%87nh%20vi%E1%BB%87n.md), decomposed into Godot 3D visual perception, PPO navigation/escort RL, Vietnamese STT/NLU/TTS voice interaction, and Domain-First Medallion audio curation.
- **Detailed Plan**: §1 Project Brief & Target Users; §2 Scope Boundaries; §3 Subsystem Success Criteria; §4 Governance & Traceability.
- **References**: [Đề cương đồ án Robot trợ lý dẫn đường bệnh viện.md](%C4%90%E1%BB%81%20c%C6%B0%C6%A1ng%20%C4%91%E1%BB%93%20%C3%A1n%20Robot%20tr%E1%BB%A3%20l%C3%BD%20d%E1%BA%ABn%20%C4%91%C6%B0%E1%BB%9Dng%20b%E1%BB%87nh%20vi%E1%BB%87n.md), [docs/OVERVIEW.md](OVERVIEW.md), [docs/MARKDOWN_INDEX.md](MARKDOWN_INDEX.md), [docs/README.md](README.md), [01_BUSINESS_UNDERSTANDING.md](progress/audio_data_mining/01_BUSINESS_UNDERSTANDING.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Project Brief & Target Users](#1-project-brief--target-users)
- [2. Scope Boundaries (In Scope vs. Out of Scope)](#2-scope-boundaries-in-scope-vs-out-of-scope)
- [3. Core Subsystem Acceptance Goals](#3-core-subsystem-acceptance-goals)
- [4. Governance & Documentation Links](#4-governance--documentation-links)

---

## 1. Project Brief & Target Users

Build and empirically validate a **simulated autonomous hospital assistant robot** inside a multi-floor **Godot 4.7** hospital environment (`24 m × 18 m` layout with rooms, corridors, lobby, doors, elevator, medical staff, and moving NPCs) tailored to **Vietnamese hospital operations**:

- **Primary Users Served:** Elderly patients, visually/mobility impaired visitors, children, and first-time outpatients asking for departments, procedures, emergency help, or physical escort.
- **Core Capabilities:**
  1. **Visual Person Detection & Approach:** Robot RGB camera (`640×480` WebSocket stream) + `YOLOv8n` + kinematic/RL control to search for and approach patients safely.
  2. **Multi-Floor Reinforcement Learning Navigation & Escort:** Custom PyTorch **PPO** policy with 2D LiDAR + tether tracking (`<= 2.5 m`) supporting `SEARCH`, `APPROACH`, `GUIDE_ESCORT` (to Floor-1 destinations or Elevator for Floors 2–4), and `CALL_STAFF` / `emergency`.
  3. **Vietnamese Spoken Dialogue Cascade:** Hospital-noise robust ASR (`PhoASR-whisper-small` fine-tuning track on `feat/data`), hybrid rule + `PhoBERT-base-v2` intent classification + hospital room-map slot resolution, and offline `VieNeu-TTS v3 Turbo` spoken replies + subtitles.

---

## 2. Scope Boundaries (In Scope vs. Out of Scope)

- **In Scope:**
  - Multi-floor Godot 4 simulation backed by domain survey layout ([hospital_map.json](../sim_vision/python/voice/hospital_map.json)).
  - Vision person detection (`YOLOv8n`), RL navigation/escorting (`PPO`), and synthetic/real Vietnamese speech-NLU-TTS dialogue benchmarking.
  - Strictly privacy-aware audio curation (quarantining withdrawn subject `F30_05`, removing duplicate recordings, keeping synthetic clones separated from real evaluation splits).
- **Strictly Out of Scope:**
  - Physical robot hardware fabrication or physical clinic deployment.
  - Medical diagnosis, clinical triage advice, or unconstrained generative responses (all robot replies come strictly from verified templates in `responses.py` and `hospital_map.json`).
  - Live integration with hospital EHR/HIS systems or real citizen ID (`CCCD`) databases.

---

## 3. Core Subsystem Acceptance Goals

| Subsystem | Primary Acceptance Metric | Baseline / Current Target | Source |
| :--- | :--- | :--- | :--- |
| **Sim_Vision (G1–G23)** | Full Godot + Python WebSocket pipeline (`YOLO` + `STT` + `NLU` + `TTS`) | `81+` GUT & `279` pytest checks passing in baseline suite | [sim_vision/PROGRESS.md](../sim_vision/PROGRESS.md) |
| **Hospital PPO RL (Phase 1)** | Mean shared reward `R_team`, zero stuck shifts, elderly tether compliance | `0.0%` stuck, `4.02` tasks/shift on 1000-seed eval (`D-032`) | [Manh.md](AI-Human-logs/Manh.md), [evaluation_report.md](../experiments/results/rl_hospital/evaluation_report.md) |
| **Pure Visual RL (Next-Gen)** | End-to-end camera-only visual search without privileged oracle patient coordinates | Active design & implementation branch `feat/pure-visual-rl` | [Vuong.md](AI-Human-logs/Vuong.md#d-044--grill-me-interview-record-pure-visual-search-rl-architecture-and-new-training-branch) |
| **Vietnamese STT / Audio (`feat/data`)** | Cleaned Medallion dataset + Human-verified labels + Hospital-noise WER & Lexicon Recall | `7`-layer cleaning (`C1`–`C7`) + `EXP-01..EXP-05` active | [01_BUSINESS_UNDERSTANDING.md](progress/audio_data_mining/01_BUSINESS_UNDERSTANDING.md), [03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md) |

---

## 4. Governance & Documentation Links

- Master index of all repository documentation and active workstreams: [docs/MARKDOWN_INDEX.md](MARKDOWN_INDEX.md).
- Living multi-track roadmap: [docs/OVERVIEW.md](OVERVIEW.md).
- Constitutional AI rules and templates: [agents/README.md](../agents/README.md).
