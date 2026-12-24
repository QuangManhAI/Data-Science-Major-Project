# Project Research & Engineering Documentation (`/docs`)

- **Motivation/Background**: Evolving project-specific research specs, roadmaps, experiment logs, audit reports, and bug post-mortems must remain strictly separated from constitutional governance rules under `agents/`.
- **Purpose**: Serve as the master navigation index for all active, completed, and superseded documentation under `docs/` for **Robo-helper-in-Hospital**.
- **Overview Pipeline**: Organizes project brief (`PURPOSE.md`), 4-track roadmap (`OVERVIEW.md`), active RL/Vision/HRI design docs, experiment records, bug post-mortems, shared agent SOPs/audits, and technical references.
- **Detailed Plan**: §1 Documentation Architecture; §2 Active & Superseded Document Index; §3 Research & Engineering Lifecycle; §4 Document Lifecycle & Timestamp Standard.
- **References**: [`../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md`](../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md), [`../agents/rules/MD_CONVENTION.md`](../agents/rules/MD_CONVENTION.md), [`shared/AUDIT_FULL_CODEBASE.md`](shared/AUDIT_FULL_CODEBASE.md).
- **Created**: 2026-07-25T00:00:00+07:00
- **Last Updated**: 2026-12-22T11:25:00+07:00

---

[STATUS: ACTIVE]

## 1. Documentation Architecture

```text
docs/
├── README.md                                  # Master research & engineering index (this file)
├── PURPOSE.md                                 # Project brief, success criteria, and boundaries
├── OVERVIEW.md                                # Living 4-track roadmap & subsystem index
├── RL_V3_DESIGN.md                            # Active Engage V3 59-D RL design & Round 1–12 results
├── VISION_UPGRADE_PLAN.md                     # Sim-to-Real Vision & ReID upgrade plan
├── UPGRADE_HRI_PLAN.md                        # HRI arms, announcer, escort monitor & ReID plan
├── RL_TRAINING_PLAN.md                        # [SUPERSEDED by RL_V3_DESIGN.md] Phase-1 31-D LiDAR plan
├── guide.md                                   # [SUPERSEDED by ../SETUP_FROM_HF.md] Early G1–G23 setup snapshot
├── VISION_REAL_FIRST_PLAN.md                  # [DRAFT] Real-photo-first YOLO26n + ReID plan
├── VOICE_DATASET_EDA.md                       # [SUPERSEDED by progress/audio_data_mining/02_DATA_UNDERSTANDING.md]
├── kich_ban_thu_am.md                         # Vietnamese hospital voice recording script
├── shared/
│   ├── AUDIT_FULL_CODEBASE.md                 # Full-repository codebase & drift audit report
│   ├── HOW_TO_SETUP_AI_AGENT.md               # 10-step AI agent onboarding SOP
│   └── HANDOFF_TEMPLATE.md                    # Inter-agent handoff template
├── reports/
│   ├── README.md                              # Domain defense reports master index
│   ├── domains/
│   │   ├── 00_END_TO_END_PROJECT_FLOW.md      # Unified end-to-end project architecture & runtime flow
│   │   ├── 01_VISION_AND_IDENTITY.md          # Vision (YOLO26n 17-class) & Patient Re-ID (YuNet + OSNet)
│   │   ├── 02_RL_NAVIGATION_AND_ENGAGEMENT.md # RL Navigation & Engagement (31-D LiDAR -> 59-D Engage V3)
│   │   ├── 03_ASR_AND_NLU.md                  # ASR (PhoASR LoRA v1/v2) & NLU (PhoBERT v2 + Rule Safety)
│   │   ├── 04_TTS_AND_DIALOGUE.md             # VieNeu-TTS v3 ONNX, Closed Policy & Godot HRI FSMs
│   │   └── 05_DIGITAL_TWIN_3D_SIM.md          # 3D Digital Twin Carving/Rigging & Godot 4.7.2 Simulation
│   └── asr_nlu_evidence/README.md             # Archived ASR/NLU evidence index (Manh & Vuong)
├── experiments/
│   ├── README.md                              # Experiment registry
│   ├── EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md  # OOD Test Hospital zero-shot & few-shot study
│   └── EXP_02_RL_VISION_DETECTOR_BENCHMARK.md     # RL policy sensitivity across vision detectors
├── bugs/
│   ├── README.md                              # Bug report registry
│   ├── BUG_01_PATIENT_ENGAGEMENT_AND_5M_FALSE_ARRIVAL.md
│   ├── BUG_02_YOLO_CLASS_METADATA_DROPPING.md
│   └── 20261103_pure_vision_multi_patient_reward_and_standup_bugs.md
├── phases/                                    # Phase doc conventions (phases/README.md)
├── progress/
│   ├── README.md                              # Session status conventions
│   └── audio_data_mining/                     # Audio CRISP-DM (00..11: PhoASR, Gipformer, PhoBERT plans)
├── AI-Human-logs/                             # Active personal decision logs (Manh.md, Tuan.md, Uyen.md, Vuong.md)
└── references/
    ├── README.md                              # Reference guides index
    ├── ML_PIPELINE_REFERENCE_v4.md            # Active CRISP-DM / KDD & ML engineering reference (v4.0)
    ├── ML_PIPELINE_REFERENCE_v3.md            # Superseded ML pipeline reference (v3.0)
    ├── GIT_AND_RELEASE_BEST_PRACTICES.md      # Git, commit gates, and release rules
    └── OPTUNA_DB_GUIDE.md                     # Optuna SQLite persistence guide
```

---

## 2. Active & Superseded Document Index

| Document | Status | Scope / Summary |
| :--- | :--- | :--- |
| [`PURPOSE.md`](PURPOSE.md) | Active | Project objective, quantitative criteria, non-goals, and compute boundaries |
| [`OVERVIEW.md`](OVERVIEW.md) | Active | 4-track architecture & deliverable roadmap (Vision, Voice/NLU/TTS, RL V3, Digital Twin) |
| [`reports/README.md`](reports/README.md) | Active | Supervisor defense dossiers ([End-to-End Flow](reports/domains/00_END_TO_END_PROJECT_FLOW.md), [Vision](reports/domains/01_VISION_AND_IDENTITY.md), [RL](reports/domains/02_RL_NAVIGATION_AND_ENGAGEMENT.md), [ASR & NLU](reports/domains/03_ASR_AND_NLU.md), [TTS & Dialogue](reports/domains/04_TTS_AND_DIALOGUE.md), [3D Twins & Godot Sim](reports/domains/05_DIGITAL_TWIN_3D_SIM.md)) |
| [`CODE_MAP.md`](CODE_MAP.md) | Active | Which file and function to open for each feature |
| [`RL_V3_DESIGN.md`](RL_V3_DESIGN.md) | Active | Engage V3 `59-D` obs / `4-D` action RL spec, Rounds 1–12 & Godot lockstep training |
| [`progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md`](progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md) | Active | Audio CRISP-DM master plan (PhoASR LoRA v2 & Gipformer v2 tracks) |
| [`progress/audio_data_mining/11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md`](progress/audio_data_mining/11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md) | Completed | PhoBERT NLU v3 fine-tuning plan for Gipformer-1.5-Hospital v2 deployment |
| [`progress/audio_data_mining/12_PHOBERT_NLU_V3_GIPFORMER_RESULTS.md`](progress/audio_data_mining/12_PHOBERT_NLU_V3_GIPFORMER_RESULTS.md) | Completed | PhoBERT NLU v3.1 results vs PhoASR+v2 (`99.18%` 10dB CV, `71.43%` OOD, ONNX INT8 `0 MB` VRAM) |
| [`progress/audio_data_mining/10_GIPFORMER_VS_PHOASR_RESULTS.md`](progress/audio_data_mining/10_GIPFORMER_VS_PHOASR_RESULTS.md) | Completed | Gipformer-1.5-Hospital v2 (`INT8`/`FP32`) vs PhoASR LoRA v2 benchmark & CPU/GPU Pareto |
| [`VISION_UPGRADE_PLAN.md`](VISION_UPGRADE_PLAN.md) | Draft | Sim-to-Real Vision/Tracking/ReID/Face upgrade plan |
| [`VISION_REAL_FIRST_PLAN.md`](VISION_REAL_FIRST_PLAN.md) | Draft | Real-photo-first YOLO26n + ReID plan |
| [`UPGRADE_HRI_PLAN.md`](UPGRADE_HRI_PLAN.md) | Partially Superseded | HRI arms, announcer, `EscortMonitor`, and YuNet/OSNet ReID integration |
| [`experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md) | Completed | Zero-shot & few-shot generalization on OOD 3-floor `room_test.tscn` |
| [`experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`](experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md) | Completed | RL policy sensitivity across vision detectors (`M2`, `T2b`, `v6`) |
| [`shared/AUDIT_FULL_CODEBASE.md`](shared/AUDIT_FULL_CODEBASE.md) | Active | Full-repo codebase, drift, security, dependency, and test audit (`AUD-1`..`AUD-20`) |
| [`../experiments/results/README.md`](../experiments/results/README.md) | Active | 5W1H index of all consolidated RL, Godot eval, and ASR benchmarks |
| [`bugs/README.md`](bugs/README.md) | Active | Bug post-mortem registry (`BUG-01`, `BUG-02`, `BUG-03`) |
| [`references/ML_PIPELINE_REFERENCE_v4.md`](references/ML_PIPELINE_REFERENCE_v4.md) | Active | Authoritative Data Mining & ML Pipeline Reference (v4.0); supersedes [`ML_PIPELINE_REFERENCE_v3.md`](references/ML_PIPELINE_REFERENCE_v3.md) |
| [`RL_TRAINING_PLAN.md`](RL_TRAINING_PLAN.md) | Superseded | Historical Phase-1 `31-D` LiDAR RL plan (superseded by [`RL_V3_DESIGN.md`](RL_V3_DESIGN.md)) |
| [`VOICE_DATASET_EDA.md`](VOICE_DATASET_EDA.md) | Superseded | Early voice EDA snapshot (superseded by [`progress/audio_data_mining/02_DATA_UNDERSTANDING.md`](progress/audio_data_mining/02_DATA_UNDERSTANDING.md)) |
| [`guide.md`](guide.md) | Superseded | Early G1–G23 snapshot (superseded by [`../SETUP_FROM_HF.md`](../SETUP_FROM_HF.md) and [`../README.md`](../README.md)) |

---

## 3. Research & Engineering Lifecycle

1. **Project Initiation:** Maintain [`PURPOSE.md`](PURPOSE.md) and track milestones in [`OVERVIEW.md`](OVERVIEW.md).
2. **Phase & Progress Tracking:** Follow [`phases/README.md`](phases/README.md) ([`../agents/templates/PHASE_DOC_TEMPLATE.md`](../agents/templates/PHASE_DOC_TEMPLATE.md)) and [`progress/README.md`](progress/README.md) ([`../agents/templates/PROGRESS_STATUS_TEMPLATE.md`](../agents/templates/PROGRESS_STATUS_TEMPLATE.md)).
3. **Hypothesis Testing:** Record experiments in [`experiments/README.md`](experiments/README.md) using [`../agents/templates/EXPERIMENT_TEMPLATE.md`](../agents/templates/EXPERIMENT_TEMPLATE.md).
4. **Defect Management:** Log bugs in [`bugs/README.md`](bugs/README.md) using [`../agents/templates/BUG_TEMPLATE.md`](../agents/templates/BUG_TEMPLATE.md) with root-cause analysis and reproducible tests.

---

## 4. Document Lifecycle & Timestamp Standard

Per [`../agents/rules/MD_CONVENTION.md`](../agents/rules/MD_CONVENTION.md):
- Every Markdown file starts with the mandatory 7-field metadata header (`Created` and `Last Updated` in ISO 8601 with explicit `+07:00` offset).
- Superseded documents carry `[STATUS: SUPERSEDED by <relative_link>]` and link to their active replacement.
- Every file, script, notebook, or directory path must be a working relative markdown link.
