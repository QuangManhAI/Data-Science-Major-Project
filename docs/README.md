# Coursework & Project Research Documentation (`/docs`)

- **Motivation/Background**: All evolving project briefs, roadmaps, data-mining tracks, experiment specs, prompt archives, and attributable AI–human decision logs live outside the immutable `/agents` constitution in `/docs`.
- **Purpose**: Serve as the central entry point and directory map for all research and engineering documentation across the Hospital Helper Robot project.
- **Overview Pipeline**: Organizes strategic governance (`PURPOSE.md`, `OVERVIEW.md`, `MARKDOWN_INDEX.md`), active audio data mining (`progress/audio_data_mining/`), experiment specs (`experiments/`), historical archives (`data_reports/audio_history/`), and decision provenance (`AI-Human-logs/`).
- **Detailed Plan**: §1 Actual `/docs` Documentation Layout; §2 Master Index & Active Track Navigation; §3 Lifecycle & Timestamp Rules.
- **References**: [docs/MARKDOWN_INDEX.md](MARKDOWN_INDEX.md), [docs/OVERVIEW.md](OVERVIEW.md), [docs/PURPOSE.md](PURPOSE.md), [agents/rules/FOLDER_STRUCTURE.md](../agents/rules/FOLDER_STRUCTURE.md), [agents/rules/MD_CONVENTION.md](../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-07-25T00:00:00+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Actual `/docs` Documentation Architecture](#1-actual-docs-documentation-architecture)
- [2. Quick Navigation by Track & Index](#2-quick-navigation-by-track--index)
- [3. Document Lifecycle & Timestamp Standard](#3-document-lifecycle--timestamp-standard)

---

## 1. Actual `/docs` Documentation Architecture

```text
docs/
├── README.md                          # This directory index
├── MARKDOWN_INDEX.md                  # Master catalog & status registry for all repo .md files
├── OVERVIEW.md                        # Living 4-track roadmap (Sim_Vision, RL, Audio/STT, NLU/TTS)
├── PURPOSE.md                         # Project brief, scope boundaries, and success criteria
├── AUDIO_DATA_STATE_SUMMARY.md        # Authoritative feat/data Medallion audio & label audit report
├── ASR_LABEL_HUMAN_FIX_WORKFLOW.md    # Discrepancy-driven HTML human label-review architecture
├── RL_TRAINING_PLAN.md                # Hospital Helper Robot PPO RL training plan (Phase 1)
├── guide.md                           # Installation and end-to-end simulation user guide
├── kich_ban_thu_am.md                 # Canonical Vietnamese patient voice-recording script & intents
├── Đề cương đồ án Robot trợ lý dẫn đường bệnh viện.md
├── AI-Human-logs/                     # Decision logs (Vuong.md, Manh.md, Tuan.md, Uyen.md)
├── PROMPT/                            # Completed G1–G23 prompt contracts (YOLO, STT, NLU/TTS)
├── progress/
│   ├── README.md
│   └── audio_data_mining/             # Active CRISP-DM STT workspace (00..03, EDA notebook, figures, cache)
├── experiments/
│   ├── README.md
│   └── PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md
├── data_reports/
│   └── audio_history/                 # Archived collection/import/audit reports (37 files + README.md)
├── phases/                            # Global phase specs index (when standalone phases are added)
├── bugs/                              # Bug post-mortems index
├── references/                        # Git/Release SOP, Optuna guide, ML Pipeline v4 (v3 superseded)
└── shared/                            # Agent setup SOP & handoff template
```

---

## 2. Quick Navigation by Track & Index

- **All `.md` files & live status breakdown:** [docs/MARKDOWN_INDEX.md](MARKDOWN_INDEX.md)
- **Active Audio/STT CRISP-DM Cleaning & Audit:** [AUDIO_DATA_STATE_SUMMARY.md](AUDIO_DATA_STATE_SUMMARY.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md), [03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md)
- **Sub-Indexes:** [progress/README.md](progress/README.md) · [experiments/README.md](experiments/README.md) · [references/README.md](references/README.md) · [phases/README.md](phases/README.md) · [bugs/README.md](bugs/README.md) · [data_reports/audio_history/README.md](data_reports/audio_history/README.md)
- **Decision Provenance:** [Vuong.md](AI-Human-logs/Vuong.md) · [Manh.md](AI-Human-logs/Manh.md) · [Tuan.md](AI-Human-logs/Tuan.md) · [Uyen.md](AI-Human-logs/Uyen.md)

---

## 3. Document Lifecycle & Timestamp Standard

Per [agents/rules/MD_CONVENTION.md](../agents/rules/MD_CONVENTION.md):
- Every project-authored Markdown file opens with the standard **7-field header** (`Motivation/Background`, `Purpose`, `Overview Pipeline`, `Detailed Plan`, `References`, `Created`, `Last Updated` in ISO 8601 `±HH:MM`).
- Lifecycle state is explicitly stamped beneath the header separator (`[STATUS: ACTIVE]`, `[STATUS: COMPLETED]`, `[STATUS: ARCHIVED]`, or `[STATUS: SUPERSEDED by ...]`).
- Any file, script, notebook, or directory mention uses a working relative Markdown link.
