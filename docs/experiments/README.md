# Experiment Specifications & Analysis Records

| Field | Value |
| :--- | :--- |
| **Document Type** | Documentation Subsystem Index |
| **Status** | Active Index |
| **Owner** | AI Agent & Human Practitioner |
| **Scope** | Experiments & Hypotheses |
| **Created** | 2026-09-06T21:05:00+07:00 |
| **Last Updated** | 2026-12-01T06:54:00+07:00 |
| **Reference** | [docs/README.md](../README.md), [agents/templates/EXPERIMENT_TEMPLATE.md](../../agents/templates/EXPERIMENT_TEMPLATE.md) |

---

## Active Experiment Plans & Specifications

| Document / Exp ID | Scope | Status | Link |
| :--- | :--- | :---: | :--- |
| **Master ASR Plan** | 1,466-clip DL Jury Audit, 4-Shard HTML v2 & Speaker-Disjoint Fine-Tuning Roadmap | `[ACTIVE]` | [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md) |
| **`EXP-01`** | Zero-Shot Multi-Architecture Baselines (`PhoASR-whisper-small`, `Zipformer-30M-RNNT`, Hotword Bias) on Gold `Val` | `[Planned]` | [§4 EXP-01](PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md#42-single-variable-experiment-table-exp-01--exp-05) |
| **`EXP-02`** | Data-Centric Label Cleaning Ablation (Raw Script vs. Phase 1 Cleaned Verbatim/Consensus Labels) | `[Planned]` | [§4 EXP-02](PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md#42-single-variable-experiment-table-exp-01--exp-05) |
| **`EXP-03`** | LoRA Adaptation Capacity & SpecAugment Regularization Ablation on RTX 4060 (8 GB) | `[Planned]` | [§4 EXP-03](PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md#42-single-variable-experiment-table-exp-01--exp-05) |
| **`EXP-04`** | Acoustic Quality Gate Ablation (Truncation & `<20 dB` SNR Clip Filtering) | `[Planned]` | [§4 EXP-04](PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md#42-single-variable-experiment-table-exp-01--exp-05) |
| **`EXP-05`** | End-to-End Hospital NLU Cascade (`ASR -> vi_number_norm -> phobert-intent`) & Locked Final `Test` | `[Planned]` | [§4 EXP-05](PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md#42-single-variable-experiment-table-exp-01--exp-05) |

---

## Purpose & Conventions

This directory contains human-readable experiment specifications, design rationales, and post-run analysis reports.

> [!NOTE]
> This directory houses Markdown analysis specifications and summaries. Raw model weights, tensorboard logs, and checkpoints live in `experiments/runs/` and `experiments/checkpoints/` and are excluded from git.

### Rules for Experiment Logging

1. Copy [agents/templates/EXPERIMENT_TEMPLATE.md](../../agents/templates/EXPERIMENT_TEMPLATE.md) into this directory:
   - e.g., `EXP_01_BASELINE_CONVNET.md`, `EXP_02_COSINE_ANNEALING.md`.
2. Clearly formulate hypotheses before launching training runs.
3. Once training completes, document quantitative results, failure analysis, and next steps in the designated sections.
