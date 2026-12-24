# Domain Defense Reports (`/docs/reports`)

- **Motivation/Background**: Throughout capstone development of **Robo-helper-in-Hospital**, technical knowledge evolved across rapid commits, bug post-mortems, Sim-to-Real twin benchmarks, and experiment logs. Supervisors and thesis evaluators require consolidated, domain-by-domain dossiers that trace model choices, data, training, failures, and quantitative evidence from the start of the project to the current `antigravity` baseline.
- **Purpose**: Serve as the central index for domain-specific technical defense reports covering Vision & Identity, RL Navigation & Engagement, ASR & NLU, TTS & Dialogue, and 3D Digital Twin & Godot Simulation dossiers.
- **Overview Pipeline**: Each domain report synthesizes verified repository ground truth (`src/`, `sim_vision/`, `models/`, `experiments/`, `docs/`) under strict 7-field `MD_CONVENTION.md` governance, linking every metric and architectural decision back to its authoritative source artifacts.
- **Detailed Plan**: §1 Domain Report Catalog; §2 End-to-End System Architecture (`Godot 4.7.2` + Python Microservices); §3 Cross-Domain Key Milestones & Governance Links.
- **References**: [`../README.md`](../README.md), [`../PURPOSE.md`](../PURPOSE.md), [`../OVERVIEW.md`](../OVERVIEW.md), [`../shared/AUDIT_FULL_CODEBASE.md`](../shared/AUDIT_FULL_CODEBASE.md), [`../../agents/rules/MD_CONVENTION.md`](../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-10T20:10:00+07:00
- **Last Updated**: 2026-12-11T09:05:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Domain Report Catalog](#1-domain-report-catalog)
- [2. End-to-End System Architecture](#2-end-to-end-system-architecture)
- [3. Cross-Domain Governance & Source Links](#3-cross-domain-governance--source-links)

---

## 1. Domain Report Catalog

| Report | Status | Core Models & Pipeline Covered | Key Defense Evidence |
| :--- | :--- | :--- | :--- |
| [`domains/00_END_TO_END_PROJECT_FLOW.md`](domains/00_END_TO_END_PROJECT_FLOW.md) ([EN HTML](html_reports/00_END_TO_END_PROJECT_FLOW.html), [VI HTML](html_reports/00_END_TO_END_PROJECT_FLOW_VI.html)) | `ACTIVE` | Unified end-to-end architecture across all 5 tracks: microservice port map (`8765`–`8781+`, `7860`), single-patient runtime sequence, offline training pipeline, and holistic defense Q&A | Cross-domain KPI scorecard, `1,212 ms`→`562.8 ms` latency budget, YOLO outdoor vs OSNet Sim→Real analysis, `EXP-01` backward transfer (`+51.83`), `425/426` tests |
| **Presentation Decks ([`slides/`](slides/))** | `ACTIVE` | [Intro V0](slides/00_PROJECT_INTRO_SLIDES_VI.html) · [**Intro V01**](slides/00_PROJECT_INTRO_SLIDES_VI_V01.html) · [Technical V0](slides/00_TECHNICAL_DEEP_DIVE_SLIDES_VI.html) · [**Technical V01**](slides/00_TECHNICAL_DEEP_DIVE_SLIDES_VI_V01.html) · [Mermaid Pack](slides/MERMAID_DIAGRAMS_FOR_SLIDES.md) | V01 reflects `EXP-02` (`T2b +25.17 / 2.83`, zero RL retrain), `T2b` default detector, `live-mode` RAM fix, and 8 real-human 3D digital twins |
| [`domains/01_VISION_AND_IDENTITY.md`](domains/01_VISION_AND_IDENTITY.md) | `ACTIVE` | `YOLO26n` 17-class (`v6`/`M2`), `YOLO26s` 2-class (`T2b` active default), `YuNet`, `OSNet x0.25`, `SFace` (eval-only), Godot `PatientIdentity` | `92.63%` Sim mAP@50, `T2b 93.4%` Real mAP@50, `99%` 2-frame escort Rank-1, `100%` Sim→Real Re-ID on `ha_v2`, `EXP-02` drop-in pass |
| [`domains/02_RL_NAVIGATION_AND_ENGAGEMENT.md`](domains/02_RL_NAVIGATION_AND_ENGAGEMENT.md) | `ACTIVE` | PPO evolution (`31-D` LiDAR → `59-D` Engage V3, `4-D` action), 5-sector camera depth (`86.4°`), `local_memory.py`, Godot Round 12 lockstep (`godot_reward.py`), EXP-01 OOD generalization | Round 12 Godot `+25.9` score / `2.83` helped/shift (vs `+0.4` Python-only), `9/9` V2 live escort, EXP-01 zero-shot vs `30-shot` (`-5.00 → +4.62`) + `+51.83` `T0` backward transfer |
| [`domains/03_ASR_AND_NLU.md`](domains/03_ASR_AND_NLU.md) | `ACTIVE` | `PhoASR-whisper-small` (Full-FT + LoRA v1/v2 `244M`) STT + `PhoBERT-base-v2-hospital-nlu` (`underthesea` + `emergency_rule`), Optuna HPO & Speaker-Grouped CV | LoRA v2 `1.87%` clean / `11.05%` `babble_10dB_2m` WER (vs `40.78%` Base); NLU v2 `99.25%` GT / `93.21%` 10dB babble (`99.33% ± 0.51%` 5-fold CV); E2E policy `99.62%` clean (`562.8 ms`) |
| [`domains/04_TTS_AND_DIALOGUE.md`](domains/04_TTS_AND_DIALOGUE.md) | `ACTIVE` | `VieNeu-TTS v3 Turbo` ONNX (`fp32`) + `MOSS-Audio-Tokenizer-Nano-ONNX`, closed 83-response policy, `hospital_map.json`, `DialogueManager`, `EscortMonitor`, `RobotAnnouncer`, `RobotArms` | `2.2%` normalized roundtrip WER (`72.3%` zero-WER); `~1–3 ms` cache hit (`1,212 ms` E2E batch `95.0%` completion); `0` hallucinations across `83` audited responses & `147` escort lines |
| [`domains/05_DIGITAL_TWIN_3D_SIM.md`](domains/05_DIGITAL_TWIN_3D_SIM.md) | `ACTIVE` | 4-tier NPCs, smartphone Object Capture + `4.5 mm` SDF∩Visual Hull carving (`reconstruct_gaps.py`), `20`-bone Rocketbox skinning, `Godot 4.7.2` `SimClock`, `room.tscn` vs `room_test.tscn` | `8` live lobby digital twins (`Patient_01..05` legacy CG removed); `ha_v2` `1.70 px` VH / `2.14 mm` ICP / `100%` `OSNet` `S→R`; `thuan v7` `0.402 mm` neck gap; OOD `26×22 m` test hospital |

---

## 2. End-to-End System Architecture

All robot perception, dialogue, navigation, and training run cleanly over localhost (`127.0.0.1`) WebSocket services orchestrated by [`run_simulation.py`](../../run_simulation.py) or lockstep-trained via [`src/training/train_godot_v3.py`](../../src/training/train_godot_v3.py):

```mermaid
flowchart LR
    subgraph GODOT["Godot 4.7.2 Simulator (30 fps)"]
        CAM["Front/Rear RGB Cameras\n(640x480 JPEG) + 15-Ray Depth"]
        PI["PatientIdentity (RAM Gallery)\n3-Tier Match + Dual Cam"]
        DM["DialogueManager + Robot\nKinematics [v, omega, tilt, ask]"]
    end

    subgraph PY["Python AI Microservices (127.0.0.1)"]
        YOLO["yolo_server.py (:8765 / :8781+)\nYOLO26n 17-class + YuNet + OSNet x0.25"]
        STT["stt_server.py (:8766)\nPhoASR-whisper-small + Rule/PhoBERT NLU"]
        TTS["tts_server.py (:8767)\nVieNeu-TTS v3 ONNX"]
        RL["rl_policy_server.py (:8768)\nPPO Engage V3 (59-D -> 4-D)"]
        TRAIN["train_godot_v3.py (:8770)\nLockstep Multi-Env PPO Trainer"]
        DASH["rl_dashboard.py (:7860)\nGradio Monitor & Plotter"]
    end

    CAM -- "WS frame (reid: enroll/track)" --> YOLO
    YOLO -- "17-class boxes + emb_b64 + face" --> PI
    DM -- "Audio utterance" --> STT
    STT -- "Transcript + Intent + Room" --> DM
    DM -- "Reply / Excuse-me text" --> TTS
    TTS -- "Synthesized audio" --> DM
    PI -- "Target/Crowd slots + Tether" --> RL
    CAM -- "5-sector camera depth" --> RL
    RL -- "[v, omega, head_pitch, ask]" --> DM
    GODOT <-- "Lockstep obs/reward" --> TRAIN
    TRAIN --> DASH
```

---

## 3. Cross-Domain Governance & Source Links

- **Master Project Index**: [`../README.md`](../README.md), [`../PURPOSE.md`](../PURPOSE.md), [`../OVERVIEW.md`](../OVERVIEW.md)
- **Repository Health & Consistency Audit**: [`../shared/AUDIT_FULL_CODEBASE.md`](../shared/AUDIT_FULL_CODEBASE.md)
- **Setup & Runtime Entrypoints**: [`../../README.md`](../../README.md), [`../../SETUP_FROM_HF.md`](../../SETUP_FROM_HF.md), [`../../run_simulation.py`](../../run_simulation.py)
- **Decision & Bug Logs**: [`../AI-Human-logs/Vuong.md`](../AI-Human-logs/Vuong.md), [`../bugs/README.md`](../bugs/README.md), [`../experiments/README.md`](../experiments/README.md)
