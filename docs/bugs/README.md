# Bug Reports & Post-Mortem Records (`docs/bugs/`)

- **Motivation/Background**: Recording significant regressions, numerical instabilities, and OS/environment defects with root-cause analysis prevents repeated failures across sessions.
- **Purpose**: Serve as the subsystem index and authoring guide for standalone bug post-mortems under `docs/bugs/`.
- **Overview Pipeline**: Standalone `BUG_<NN>_<SHORT>.md` files are placed here whenever cross-cutting defects occur; data-specific audio/path issues on `feat/data` are currently tracked in [AUDIO_DATA_STATE_SUMMARY.md](../AUDIO_DATA_STATE_SUMMARY.md) and [03_DATA_CLEANING_PLAN.md](../progress/audio_data_mining/03_DATA_CLEANING_PLAN.md).
- **Detailed Plan**: §1 Current Recorded Defects; §2 Rules for Bug Reports.
- **References**: [docs/README.md](../README.md), [docs/MARKDOWN_INDEX.md](../MARKDOWN_INDEX.md), [agents/templates/BUG_TEMPLATE.md](../../agents/templates/BUG_TEMPLATE.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Current Defect Records](#1-current-defect-records)
- [2. Rules for Bug Reports](#2-rules-for-bug-reports)

---

## 1. Current Defect Records

- No standalone `BUG_<NN>_*.md` files are filed in `docs/bugs/` yet.
- Resolved & active dataset/audio anomalies (`25` Windows NFD `Male 30` paths fixed in `D-080`, ADTS packet truncation, container mismatches, label mismatches) are documented in [AUDIO_DATA_STATE_SUMMARY.md](../AUDIO_DATA_STATE_SUMMARY.md) and [03_DATA_CLEANING_PLAN.md](../progress/audio_data_mining/03_DATA_CLEANING_PLAN.md).

---

## 2. Rules for Bug Reports

1. Copy [agents/templates/BUG_TEMPLATE.md](../../agents/templates/BUG_TEMPLATE.md) into this directory (`BUG_01_<SHORT>.md`).
2. Document 5-Whys root cause and link the regression test in `tests/`.
