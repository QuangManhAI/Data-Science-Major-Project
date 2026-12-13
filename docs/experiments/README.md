# Experiment Specifications & Analysis Records

| Field | Value |
| :--- | :--- |
| **Document Type** | Documentation Subsystem Index |
| **Status** | Active Index |
| **Owner** | AI Agent & Human Practitioner |
| **Scope** | Experiments & Hypotheses |
| **Created** | 2026-09-06T21:05:00+07:00 |
| **Last Updated** | 2026-12-13T16:35:00+07:00 |
| **Reference** | [docs/README.md](../README.md), [agents/templates/EXPERIMENT_TEMPLATE.md](../../agents/templates/EXPERIMENT_TEMPLATE.md) |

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
| Merged Sim + Real YOLO26n (`Phase 1 & 2`) | `v7-Boost` + 4 Public sets (4-Tier Mask) | `[COMPLETED]` | [EXP_01_YOLO26_SIM_REAL_MERGED.md](EXP_01_YOLO26_SIM_REAL_MERGED.md) · [Visual Report](../../experiments/results/hospital_merged_benchmark.md) |


### Active Clean v3 Pipeline (COCO-from-Scratch, Pre-Colab Run)

| Exp ID | Title | Status | Base Model | Dataset | Script / Notebook |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`EXP-02`](EXP_02_YOLO26_V3_CLEAN_FROM_BASE.md) | YOLO26n Clean v3 — Fine-tune Thẳng Từ COCO Gốc + Semantic Init + Val Early Stop | Active | `models/yolo26n/yolo26n.pt` | `hospital_merged_yolo26_v3` | [`finetune_yolo26_v3_colab.ipynb`](../../notebooks/finetune_yolo26_v3_colab.ipynb) |
