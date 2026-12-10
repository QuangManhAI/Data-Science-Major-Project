# Bug Reports & Post-Mortem Records

- **Motivation/Background**: Significant technical defects, reward leaks, coordinate drifts, and integration regressions require centralized post-mortem tracking with root-cause analyses and regression test references.
- **Purpose**: Maintain the canonical index of active and resolved bug reports under `docs/bugs/`.
- **Overview Pipeline**: Registers each bug report instantiated from `agents/templates/BUG_TEMPLATE.md` with severity, status, and affected components.
- **Detailed Plan**: §1 Bug Report Registry; §2 Purpose & Conventions.
- **References**: [`../README.md`](../README.md), [`../../agents/templates/BUG_TEMPLATE.md`](../../agents/templates/BUG_TEMPLATE.md), [`../../agents/rules/MD_CONVENTION.md`](../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

[STATUS: ACTIVE]

## 1. Bug Report Registry

| Bug ID | Title | Status | Severity | Category | Target Component |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`BUG-01`](BUG_01_PATIENT_ENGAGEMENT_AND_5M_FALSE_ARRIVAL.md) | Seated Patient 5m False Arrival Trigger & Multi-NPC Dialogue Crosstalk | Completed | High | Simulation / Dialogue | [`hospital_npc.gd`](../../sim_vision/godot/scripts/hospital_npc.gd), [`main.gd`](../../sim_vision/godot/scripts/main.gd) |
| [`BUG-02`](BUG_02_YOLO_CLASS_METADATA_DROPPING.md) | YOLO Multi-Class Bounding Box Label Dropping in Vision Client | Completed | Medium | Vision Pipeline | [`vision_client.gd`](../../sim_vision/godot/scripts/vision_client.gd), [`detector.py`](../../sim_vision/python/detector.py) |
| [`BUG-03`](20261103_pure_vision_multi_patient_reward_and_standup_bugs.md) | Phantom Reward Spike, Seated Chair NavGrid Trap & Elevator Early Delivery | Completed | High | RL Training Env | [`hospital_env_vision.py`](../../src/training/hospital_env_vision.py), [`hospital_env_pure_vision.py`](../../src/training/hospital_env_pure_vision.py) |

---

## 2. Purpose & Conventions

This directory tracks significant technical bugs, regression incidents, numerical instability issues, and environment gotchas.

### Rules for Bug Reports

1. Copy [`agents/templates/BUG_TEMPLATE.md`](../../agents/templates/BUG_TEMPLATE.md) into this directory (e.g., `BUG_01_CUDA_OOM_DATALOADER.md`).
2. Follow the 5-Whys methodology to identify the true root cause, not just the surface fix.
3. Record the exact regression test added to [`tests/`](../../tests) that permanently prevents recurrence.
