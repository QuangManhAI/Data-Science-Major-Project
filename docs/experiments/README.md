# Experiment Specifications & Analysis Records

| Field | Value |
| :--- | :--- |
| **Document Type** | Documentation Subsystem Index |
| **Status** | Active Index |
| **Owner** | AI Agent & Human Practitioner |
| **Scope** | Experiments & Hypotheses |
| **Created** | 2026-09-06T21:05:00+07:00 |
| **Last Updated** | 2026-12-21T09:30:00+07:00 |
| **Reference** | [docs/README.md](../README.md), [agents/templates/EXPERIMENT_TEMPLATE.md](../../agents/templates/EXPERIMENT_TEMPLATE.md) |

---

[STATUS: ACTIVE]

## Experiment Registry

| ID | Title | Status | Summary |
| :--- | :--- | :---: | :--- |
| **EXP-01** | [Zero-Shot & Few-Shot Generalization of PPO Engage V3 on an Unseen Test Hospital Environment](EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md) | Completed | Built 3-floor `room_test.tscn`; Zero-Shot (`PPO-Sim` retained 75% vs `43%` for `PPO-Godot T0 Fine-tuned`), 30-shot `T4` adaptation lifted score `-5.00 → +4.62`, and `n=6` `T0` forgetting check showed zero forgetting (`2.33 → 2.33` helped, score `-37.67 → +14.17`). |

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

---

## Indexed Benchmarks & Experiment Reports

| Benchmark / Experiment | Target | Status | Report & Charts |
| :--- | :--- | :--- | :--- |
| Digital Twin Sim-to-Real (`Nhat_sgod`) | `human_m06` (`v48` in Godot) vs `Nhật_3a` | `[COMPLETED]` | [NHAT_SGOD_SIM2REAL_BENCHMARK.md](benchmarks/nhat_sgod/NHAT_SGOD_SIM2REAL_BENCHMARK.md) |
