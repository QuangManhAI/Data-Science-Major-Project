# Reusable References Index (`docs/references/`)

- **Motivation/Background**: Complex toolchains, Git/release gates, HPO persistence, and end-to-end ML/DM workflows require reusable reference guides without cluttering constitutional rules in `/agents`.
- **Purpose**: Index all canonical reference guides in `docs/references/` and explicitly distinguish active guides from superseded versions.
- **Overview Pipeline**: Maintained alongside [docs/README.md](../README.md) and [agents/templates/REFERENCE_TEMPLATE.md](../../agents/templates/REFERENCE_TEMPLATE.md); updated whenever reference guides are added or superseded.
- **Detailed Plan**: §1 Canonical Guides Registry; §2 Conventions for Adding References.
- **References**: [docs/README.md](../README.md), [docs/MARKDOWN_INDEX.md](../MARKDOWN_INDEX.md), [agents/templates/REFERENCE_TEMPLATE.md](../../agents/templates/REFERENCE_TEMPLATE.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Canonical Guides Registry](#1-canonical-guides-registry)
- [2. Conventions for Adding References](#2-conventions-for-adding-references)

---

## 1. Canonical Guides Registry

| Document | Topic | Lifecycle Status | Description |
| :--- | :--- | :---: | :--- |
| [GIT_AND_RELEASE_BEST_PRACTICES.md](GIT_AND_RELEASE_BEST_PRACTICES.md) | Git, CI, and Releases | `[STATUS: ACTIVE]` | Rules for conventional commits, human push approval gates, and artifact releases. |
| [ML_PIPELINE_REFERENCE_v4.md](ML_PIPELINE_REFERENCE_v4.md) | Data Mining & ML Pipeline v4 | `[STATUS: ACTIVE]` | Current 7-phase Data Mining & ML engineering blueprint (PyTorch + Hugging Face/ASR/LLMs). |
| [OPTUNA_DB_GUIDE.md](OPTUNA_DB_GUIDE.md) | Optuna HPO Persistence | `[STATUS: ACTIVE]` | Inspecting, filtering, and reporting on SQLite-persisted Optuna studies. |
| [ML_PIPELINE_REFERENCE_v3.md](ML_PIPELINE_REFERENCE_v3.md) | Legacy ML Pipeline v3 | `[STATUS: SUPERSEDED]` | Historical 18-step guide superseded by [ML_PIPELINE_REFERENCE_v4.md](ML_PIPELINE_REFERENCE_v4.md). |

---

## 2. Conventions for Adding References

Copy [agents/templates/REFERENCE_TEMPLATE.md](../../agents/templates/REFERENCE_TEMPLATE.md) into `docs/references/<TOPIC>.md`, keep the 7-field header with `[STATUS: ACTIVE]`, and add the entry to this index.
