# Project Purpose & Requirements — Robo-helper-in-Hospital

- **Motivation/Background**: Elderly patients, visually impaired visitors, wheelchair users, and first-time hospital visitors frequently struggle with self-service kiosks and wayfinding signage, overloading busy hospital reception desks. Developing and validating a multimodal autonomous guide robot inside a realistic 3D hospital simulation enables safe end-to-end research across perception, Vietnamese spoken dialogue, and reinforcement learning navigation without physical hardware risks.
- **Purpose**: Establish the canonical project brief, measurable success criteria, explicit non-goals, compute constraints, and required deliverables for **Robo-helper-in-Hospital**.
- **Overview Pipeline**: Synthesizes the project proposal, empirical perception/ASR/NLU/TTS benchmarks, and Engage V3 RL simulation requirements into a single locked specification guiding all engineering tracks.
- **Detailed Plan**: §1 Context & Motivation; §2 Problem Statement; §3 Operational Boundaries & Success Criteria; §4 Locked Objective; §5 Downstream References.
- **References**: [`README.md`](README.md), [`OVERVIEW.md`](OVERVIEW.md), [`RL_V3_DESIGN.md`](RL_V3_DESIGN.md), [`shared/HOW_TO_SETUP_AI_AGENT.md`](shared/HOW_TO_SETUP_AI_AGENT.md), [`Đề cương đồ án Robot trợ lý dẫn đường bệnh viện.md`](Đề%20cương%20đồ%20án%20Robot%20trợ%20lý%20dẫn%20đường%20bệnh%20viện.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

[STATUS: ACTIVE]

## 1. Context & Motivation

This document is the canonical source of truth for *why* **Robo-helper-in-Hospital** exists and what boundaries govern every research phase, model selection, simulation harness, and evaluation protocol.

---

## 2. Problem Statement

Design and verify an **offline-capable, multimodal Vietnamese hospital guide robot** inside a 3-floor 3D **Godot 4.7.2** hospital simulation that can:
1. Patrol hospital corridors and detect patients, staff, and medical obstacles using onboard vision (`YOLO26n` 17-class detection + 5-sector front-camera depth).
2. Engage patients naturally using learned **Engage V3 PPO** policies (`59-D` observation → `4-D` continuous control: linear/angular velocity, head pitch tilt, and verbal ask/excuse trigger).
3. Understand Vietnamese spoken requests under hospital distance/ambient noise (`PhoASR-whisper-small` fine-tuned STT + rule-based / `PhoBERT-base-v2-hospital-nlu` intent & slot extraction) and respond safely via `VieNeu-TTS v3 Turbo` ONNX without offering medical advice.
4. Enroll and track the escorted patient's appearance (`YuNet` face detection + `OSNet x0.25` full-body ReID) across multi-floor elevator transits (`Floor 1 ↔ Floor 2/3`), pausing or re-engaging when the patient lags behind.

---

## 3. Operational Boundaries & Success Criteria

- **Problem & Need:** Rule-based navigation and scripted dialogue break down in crowded multi-floor hospital hallways when patients approach from blind angles, lag behind, stop mid-escort, or block doorways; an integrated RL + Vision + Vietnamese HRI stack is needed to outperform pure rule-based baselines.
- **Success Criteria:**
  - **Vision & ReID:** 17-class `YOLO26n` (`yolo26n_hospital_robot_best_map92.6.pt`, 92.6% mAP50) reliably separates `patient`, `doctor`, and 15 hospital obstacle classes; `YuNet + OSNet x0.25` maintains target identity lock without storing biometric data beyond the active shift.
  - **Vietnamese Voice & NLU:** Fine-tuned `PhoASR-whisper-small` (`phoasr_small_hospital_best`) reduces test WER vs baseline (`19.05% → 9.44%` on `n = 405` test clips); NLU + safety policy achieves high routing accuracy while enforcing deterministic emergency escalation (`call_staff` / `emergency`) and zero medical advice.
  - **RL Engage V3 (`59-D`):** Direct Godot-trained PPO (`PPOHospital-EngageV3_best.pt`) beats rule-based and Python-only baselines on in-distribution 3-floor shifts (`+25.9` Godot score, `2.83` patients helped / `480 s` shift in Round 12) and adapts cleanly to unseen OOD hospital layouts ([`EXP-01`](experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md)).
  - **100% Offline Runtime & Reproducibility:** Zero cloud API calls during runtime simulation; reproducible `pytest` and Godot GUT test suites.
- **Explicit Non-Goals (Out of Scope):**
  - Physical robot hardware fabrication or real-world clinical deployment.
  - Medical diagnosis, clinical triage advice, or LLM free-form hallucinated medical responses.
  - Live integration with hospital EHR/HIS systems or persistent storage of patient biometric embeddings.
- **Hardware & Compute Constraints:** Must run offline on developer workstations (Apple Silicon `MPS` or Windows/Linux single NVIDIA GPU e.g. RTX 4060 8 GB VRAM) using Godot `4.7.2` standard edition, Python `3.11–3.12`, and OpenJDK `8/17`.
- **Audience & Deliverables:** Capstone graduation thesis / research engineering portfolio deliverables including modular codebase ([`src/`](../src), [`sim_vision/`](../sim_vision)), trained checkpoints ([`experiments/checkpoints/`](../experiments/checkpoints)), quantitative evaluation artifacts ([`../experiments/results/README.md`](../experiments/results/README.md)), and experiment reports ([`experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md)).

---

## 4. Locked Objective

```text
Build and empirically validate an offline multimodal Vietnamese hospital guide robot in Godot 4.7.2 combining 17-class YOLO26n + YuNet/OSNet ReID, fine-tuned PhoASR + PhoBERT/rule NLU + VieNeu-TTS, and a 59-D Engage V3 PPO policy trained directly in lockstep simulation to outperform rule-based baselines across multi-floor patient engagement, escorting, and unseen-layout generalization.
```

---

## 5. Downstream References

- Master Documentation Index: [`docs/README.md`](README.md)
- Living 4-Track Roadmap: [`docs/OVERVIEW.md`](OVERVIEW.md)
- Active RL Design: [`docs/RL_V3_DESIGN.md`](RL_V3_DESIGN.md)
- Project Onboarding & Setup: [`README.md`](../README.md), [`SETUP_FROM_HF.md`](../SETUP_FROM_HF.md)
- Agent Setup SOP: [`docs/shared/HOW_TO_SETUP_AI_AGENT.md`](shared/HOW_TO_SETUP_AI_AGENT.md)
