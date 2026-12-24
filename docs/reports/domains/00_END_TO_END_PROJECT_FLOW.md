# Domain Defense Report 00 — Unified End-to-End Project Architecture & Flow

- **Motivation/Background**: While reports `01` through `05` examine Vision & Identity, RL Navigation, ASR & NLU, TTS & Dialogue, and 3D Digital Twins individually, supervisors need a single system-level blueprint showing how all five subsystems connect during offline training, real-time hospital escorting, and Sim-to-Real evaluation.
- **Purpose**: Provide the master end-to-end synthesis of **Robo-helper-in-Hospital**, uniting the runtime microservice loop, single-patient interaction sequence, offline training/reconstruction pipelines, cross-domain KPI scorecard, trade-offs, and holistic defense Q&A.
- **Overview Pipeline**: Synthesizes verified architecture contracts and metrics across [`01_VISION_AND_IDENTITY.md`](01_VISION_AND_IDENTITY.md), [`02_RL_NAVIGATION_AND_ENGAGEMENT.md`](02_RL_NAVIGATION_AND_ENGAGEMENT.md), [`03_ASR_AND_NLU.md`](03_ASR_AND_NLU.md), [`04_TTS_AND_DIALOGUE.md`](04_TTS_AND_DIALOGUE.md), and [`05_DIGITAL_TWIN_3D_SIM.md`](05_DIGITAL_TWIN_3D_SIM.md).
- **Detailed Plan**: §1 Executive Summary & System Scope; §2 Master Project Timeline; §3 Unified Runtime Architecture & Port Map; §4 End-to-End Single-Patient Runtime Sequence; §5 Offline Data, Training & Sim-to-Real Pipeline; §6 Cross-Domain KPI Scorecard; §7 Cross-Cutting Trade-Offs & Integration Gaps; §8 System-Level Supervisor Q&A; §9 Master Navigation Index.
- **References**: [`README.md`](../README.md), [`01_VISION_AND_IDENTITY.md`](01_VISION_AND_IDENTITY.md), [`02_RL_NAVIGATION_AND_ENGAGEMENT.md`](02_RL_NAVIGATION_AND_ENGAGEMENT.md), [`03_ASR_AND_NLU.md`](03_ASR_AND_NLU.md), [`04_TTS_AND_DIALOGUE.md`](04_TTS_AND_DIALOGUE.md), [`05_DIGITAL_TWIN_3D_SIM.md`](05_DIGITAL_TWIN_3D_SIM.md), [`../shared/AUDIT_FULL_CODEBASE.md`](../../shared/AUDIT_FULL_CODEBASE.md).
- **Created**: 2026-12-11T08:48:00+07:00
- **Last Updated**: 2026-12-11T08:48:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Executive Summary & System Scope](#1-executive-summary--system-scope)
- [2. Master Project Timeline](#2-master-project-timeline)
- [3. Unified Runtime Architecture & Port Map](#3-unified-runtime-architecture--port-map)
- [4. End-to-End Single-Patient Runtime Sequence](#4-end-to-end-single-patient-runtime-sequence)
- [5. Unified Offline Data, Training & Sim-to-Real Pipeline](#5-unified-offline-data-training--sim-to-real-pipeline)
- [6. Cross-Domain Quantitative KPI Scorecard](#6-cross-domain-quantitative-kpi-scorecard)
- [7. Cross-Cutting Integration Findings & System Trade-Offs](#7-cross-cutting-integration-findings--system-trade-offs)
- [8. System-Level Supervisor Q&A (Defense Preparation)](#8-system-level-supervisor-qa-defense-preparation)
- [9. Master Navigation Index](#9-master-navigation-index)

---

## 1. Executive Summary & System Scope

**Robo-helper-in-Hospital** is an autonomous Vietnamese-speaking hospital assistant robot built on a **modular, localhost WebSocket microservice architecture** orchestrated by [`run_simulation.py`](../../../run_simulation.py) around a **Godot `4.7.2` Forward+ 3D multi-floor hospital**:

- **Zero-LiDAR, Zero-Hallucination Design:** Instead of relying on an expensive 360° planar LiDAR or an unconstrained generative LLM, the robot fuses **`YOLO26n` (17 hospital classes)** + **`YuNet` + `OSNet x0.25`** + **5-sector front-camera depth (`86.4°` HFOV, `4.0 m`)** with **`PhoASR-whisper-small`**, **`PhoBERT-base-v2-hospital-nlu` + rule safety override**, and **`VieNeu-TTS v3 Turbo` ONNX** backed by a grounded **83-response closed template policy** ([`hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json)) and **`59-D → 4-D` Engage V3 PPO** navigation.
- **Full-Stack Determinism & Privacy:** Godot's [`SimClock`](../../../sim_vision/godot/scripts/sim_clock.gd) (`hold/release` lockstep) synchronizes variable-latency Python AI microservices, while patient `512-D` Re-ID embeddings exist strictly in Godot session RAM (`MAX_TEMPLATES = 8`) and wipe cleanly on `reset()`.
- **Rigorous Cross-Domain Stress Testing:** Evaluated both synthetically (10 Rocketbox NPCs, 40-ep dialogue batch, `480 s` 3-floor lockstep shifts) and out-of-distribution via **5 real-human 3D Digital Twins** (`patient_m02`, `human_m06`, `tien_v2`, `thuan`, `ha_v2`), a **4-condition acoustic noise testbench (`N=265`)**, and an **unseen 3-floor L-shaped/T-junction hospital (`EXP-01`)**.

---

## 2. Master Project Timeline (`2026-10-21` → `2026-12-11`)

| Period | Cross-Domain Phase | Key Deliverables & Technical Leaps | Lead Report |
| :--- | :--- | :--- | :--- |
| **Oct 21–26** | **Phase 1: Foundation Pilots** | `YOLOv8n` WS (`:8765`); 70-clip base PhoASR + G14 rule (`:8766`); G19 PhoBERT v1 + VieNeu-TTS v3 (`:8767`); `31-D` 17-ray LiDAR PPO + Godot `DialogueManager` (40-ep E2E `95.0%`). | [`01`](01_VISION_AND_IDENTITY.md), [`02`](02_RL_NAVIGATION_AND_ENGAGEMENT.md), [`03`](03_ASR_AND_NLU.md), [`04`](04_TTS_AND_DIALOGUE.md) |
| **Oct 27–Nov 11** | **Phase 2: 17-Class Pure Vision & Full-FT Voice** | Switched to **`YOLO26n` v6 (`92.63% mAP@50`)** + fixed `BUG-02`; pruned `37-D → 29-D → 21-D` Pure-Vision V2 (`9/9 = 100%` live 3-floor Godot escort); fixed `BUG-01` & `+3,485` reward leak; 1,726-clip EDA + Full-FT ASR (`9.44%` test WER); HRI Arms/Announcer/EscortMonitor (`147` escort lines). | [`01`](01_VISION_AND_IDENTITY.md), [`02`](02_RL_NAVIGATION_AND_ENGAGEMENT.md), [`03`](03_ASR_AND_NLU.md), [`04`](04_TTS_AND_DIALOGUE.md) |
| **Nov 12–16** | **Phase 3A: Identity Re-ID & Engage V3 (`59-D`)** | Added `YuNet + OSNet x0.25` + `10 Hz` rear camera (`PatientIdentity`); evolved PPO `31-D → 45-D → 59-D` (`4-D` continuous `[v, ω, tilt, ask]`, `local_memory.py`); Round 12 Godot direct lockstep fine-tuning (`+0.4 → +25.9` score, `PPOHospital-EngageV3_best.pt`); fixed `225 s` TTS interruption hang. | [`01`](01_VISION_AND_IDENTITY.md), [`02`](02_RL_NAVIGATION_AND_ENGAGEMENT.md), [`04`](04_TTS_AND_DIALOGUE.md) |
| **Dec 01–09** | **Phase 3B: Medallion Voice & 3D Digital Twins** | Cleaned `1,466` Medallion Gold audio clips (`23` speakers); **PhoASR LoRA v1/v2** (`1.87%` clean / `11.05%` 10dB babble WER) & **PhoBERT NLU v2** (`99.25%` GT / `93.21%` 10dB); built `4.5 mm` SDF∩VH 3D twin pipeline & wired `Nhat_sgod`, `Thuan v7`, `Tien v2`, `Huy`. | [`03`](03_ASR_AND_NLU.md), [`05`](05_DIGITAL_TWIN_3D_SIM.md) |
| **Dec 09–11** | **Phase 4: `EXP-01` OOD Eval, `ha_v2` & Codebase Audit** | Built unseen 3-floor [`room_test.tscn`](../../../sim_vision/godot/scenes/room_test.tscn) (`EXP-01`: `30-shot` adaptation `-5.00 → +4.62` + `+51.83` `T0` backward transfer); benchmarked `ha_v2` (`100%` OSNet `S→R`, exposed YOLO FT `3.3%` outdoor domain overfit) & wired `Patient_09`; fixed 20 audit findings (`425/426` pytest pass, `0` failures). | [`01`](01_VISION_AND_IDENTITY.md), [`02`](02_RL_NAVIGATION_AND_ENGAGEMENT.md), [`05`](05_DIGITAL_TWIN_3D_SIM.md), [`AUDIT`](../../shared/AUDIT_FULL_CODEBASE.md) |

---

## 3. Unified Runtime Architecture & Port Map

Every subsystem binds strictly to `127.0.0.1` (`0` port conflicts, `0` external network calls at runtime):

| Port | Service / Script | Protocol & Payload | Latency / Rate Target | Connected Godot Node / Client |
| :--- | :--- | :--- | :--- | :--- |
| **`8765`** (`8781+` train) | [`yolo_server.py`](../../../sim_vision/python/yolo_server.py) | WS JPEG (`640×480`) ↔ 17-class boxes + `emb_b64` (`512-D`) + `face` (`enroll`/`track`) | `5–30 Hz` front, `10 Hz` rear (`~5.4 ms` YOLO + `~9 ms` OSNet) | [`vision_client.gd`](../../../sim_vision/godot/scripts/vision_client.gd) → [`patient_identity.gd`](../../../sim_vision/godot/scripts/patient_identity.gd) |
| **`8766`** | [`stt_server.py`](../../../sim_vision/python/voice/stt_server.py) | WS clip/audio (`16 kHz`) ↔ transcript + `intent` + `slots` + `action` + `response` | `~0.5–1.1 s` STT + `9–31 ms` NLU | `SttClient` → [`dialogue_manager.gd`](../../../sim_vision/godot/scripts/dialogue_manager.gd) |
| **`8767`** | [`tts_server.py`](../../../sim_vision/python/tts/tts_server.py) | WS text (`Ngọc Huyền`, `≤300` chars) ↔ `24 kHz` mono PCM16 + `cache_hit` | `1–3 ms` cache hit (`~2 s` cold CPU miss) | [`tts_client.gd`](../../../sim_vision/godot/scripts/tts_client.gd) → [`robot_voice.gd`](../../../sim_vision/godot/scripts/robot_voice.gd) & [`robot_announcer.gd`](../../../sim_vision/godot/scripts/robot_announcer.gd) |
| **`8768`** | [`rl_policy_server.py`](../../../sim_vision/python/rl_policy_server.py) | WS `59-D` state ↔ `4-D` `[v, ω, head_pitch, ask]` (also supports `21-D` V2 / `31-D` Legacy) | `5 Hz` (`STEP_DT_S = 0.2 s`, `< 1 ms` MLP) | [`rl_policy_client.gd`](../../../sim_vision/godot/scripts/rl_policy_client.gd) → [`rl_controller.gd`](../../../sim_vision/godot/scripts/rl_controller.gd) |
| **`8770`** | [`train_godot_v3.py`](../../../src/training/train_godot_v3.py) | WS lockstep trainer step metrics (`480 s` episodes, `3` train + `1` eval envs) | `4,096` rollout steps / update | [`train_env.gd`](../../../sim_vision/godot/scripts/train_env.gd) & [`sim_clock.gd`](../../../sim_vision/godot/scripts/sim_clock.gd) |
| **`7860`** | [`rl_dashboard.py`](../../../src/ui/rl_dashboard.py) | Localhost Gradio UI (`--share`/`0.0.0.0` guarded by unauth warning) | On-demand live monitoring | Reads `experiments/train/runs/`, `experiments/generalization_test/**/runs/` |

```mermaid
flowchart LR
    subgraph GODOT["Godot 4.7.2 Simulator (30 fps, SimClock Lockstep)"]
        CAM["Front/Rear RGB (640x480) + 15-Ray Depth (86.4 deg, 4.0m)"]
        TRACK["PatientIdentity (RAM Gallery MAX=8, Dual-Cam)"]
        HRI["DialogueManager + EscortMonitor + RobotAnnouncer + RobotArms (Layer 9)"]
        CTRL["Robot Kinematics: v in [0,0.8] m/s, omega in [-1.2,1.2] rad/s, Pitch [-15,+30] deg"]
        TWINS["5 Digital Twins (Huy, Nhat, Tien, Thuan, Ha) + Rocketbox Staff/Walkers"]
    end

    subgraph PY["Python Localhost Microservices (127.0.0.1, run_simulation.py)"]
        YOLO["YOLO Server (:8765)\nYOLO26n 17-Class + YuNet + OSNet x0.25"]
        STT["STT+NLU Server (:8766)\nPhoASR + emergency_rule + underthesea/PhoBERT v2 + Policy"]
        TTS["TTS Server (:8767)\nVieNeu-TTS v3 ONNX fp32 + MOSS Codec + SHA-1 Cache"]
        RL["RL Policy Server (:8768)\nPPO Engage V3 (59-D -> 4-D) + local_memory"]
        TR["Godot Lockstep Trainer (:8770)\ntrain_godot_v3.py + godot_reward.py"]
        DASH["Gradio Dashboard (:7860)\nrl_dashboard.py"]
    end

    TWINS -. "Rendered in viewports" .-> CAM
    CAM -- "JPEG + reid mode" --> YOLO
    YOLO -- "17-class boxes + 512-D emb + face" --> TRACK
    CAM & TRACK -- "Depth + Slots + Tether + VAD/DOA" --> RL
    RL -- "[v, omega, tilt, ask]" --> CTRL
    HRI -- "16 kHz Speech" --> STT
    STT -- "Transcript + Action + Map Target" --> HRI
    HRI -- "Template Text" --> TTS
    TTS -- "24 kHz PCM16" --> HRI
    CTRL <--> TR
    TR --> DASH
```

---

## 4. End-to-End Single-Patient Runtime Sequence

The sequence below traces one complete patient lifecycle — from lobby detection through spoken intent resolution, multi-floor elevator escort, crowd yielding, lag recovery, delivery, and biometric RAM wipe:

```mermaid
sequenceDiagram
    autonumber
    participant NPC as Patient NPC (e.g., Patient_09 Ha)
    participant GD as Godot Main + DialogueManager + PatientIdentity
    participant YOLO as YOLO+ReID (:8765)
    participant RL as RL Policy (:8768)
    participant STT as STT+NLU+Policy (:8766)
    participant TTS as VieNeu-TTS (:8767)

    loop Search & Approach (5 Hz RL, 5-30 Hz Vision)
        GD->>YOLO: Front frame (mode="track")
        YOLO-->>GD: class=patient (0), class=doctor (1), 512-D emb
        GD->>RL: 59-D obs (depth, boxes, ObstacleMemory, PatientTrack)
        RL-->>GD: [v, omega, head_pitch, ask]
    end

    Note over GD,RL: Within <=2.5m, RL sets ask > 0.5 ("Can toi giup gi khong a?")
    NPC->>GD: Approaches (dist <= 2.0m), enters TALK -> DialogueManager state = LISTEN
    GD->>YOLO: Front frame (mode="enroll")
    YOLO-->>GD: patient emb_b64 + YuNet face=true (inside speaker DOA)
    GD->>GD: PatientIdentity locks enrollment anchor (max 3 anchors, RAM only)

    NPC->>STT: Vietnamese utterance (e.g., "Chi giup toi den phong 302 voi")
    STT->>STT: audio_sim -> PhoASR -> emergency_rule -> underthesea+PhoBERT v2 -> slots(302) -> guide
    STT-->>GD: intent="dan_duong", target="room_302", response="Moi anh chi di theo toi den Phong 302..."
    GD->>TTS: speak(utt_id, response, voice="Ngoc Huyen")
    TTS-->>GD: 24 kHz PCM16 (~2 ms SHA-1 cache hit) -> RobotVoice + Subtitle

    loop Multi-Floor Escort (Front + 10 Hz Rear Cam)
        GD->>YOLO: Front & Rear frames (mode="track")
        YOLO-->>GD: Patient OSNet emb_b64 across 0-180 deg back views
        GD->>GD: PatientIdentity matches (appearance/continuity/close) & updates back template
        GD->>RL: 59-D obs -> Robot rides Elevator (Floor 1 -> Floor 3)
        alt Bystander blocks doorway (<=1.5m)
            RL-->>GD: a[3] > 0.5 -> RobotAnnouncer plays "excuse_me" -> NPC yields
        else Patient stops/lags (>2.8m)
            RL-->>GD: Robot slows/turns via PatientTrack, a[3] > 0.5 -> "Anh/chi di tiep duoc khong a?"
        end
    end

    GD->>TTS: speak("arrive", "Chung ta da den Phong 302...") via RobotAnnouncer (utt_id >= 1M)
    GD->>GD: PatientIdentity.reset() wipes all 512-D templates from RAM
```

---

## 5. Unified Offline Data, Training & Sim-to-Real Pipeline

All runtime checkpoints and 3D assets are produced by four coordinated offline training & synthesis pipelines:

```mermaid
flowchart TB
    subgraph T1["Track 1: Vision & 3D Digital Twins"]
        VDATA["4,901 Golden Hospital Frames (17 Classes, SHA-256 Zero-Leak)"] --> YFT["YOLO26n v6 Golden (yolo26n_hospital_robot_best_map92.6.pt)"]
        VID["2x 360 Smartphone Videos (<name>_1.mp4, _2.mp4)"] --> SCAN["Apple Object Capture + Person Masks\n+ 4.5mm SDF cap VH + 20-Bone FK Skinning"]
        SCAN --> TWINS5["5 Wired Lobby Twins + HA/Thuan Sim-to-Real Benchmarks"]
    end

    subgraph T2["Track 2: Vietnamese Voice (ASR, NLU & TTS)"]
        RAWV["1,553 Raw -> 1,466 Clean Silver Audio (5-step DSP + Gemini Relabel)\n+ Bud500 (240 refs) -> OmniVoice Child/Elder Synth"] --> GOLD["Gold Speaker-Disjoint Splits (946 / 255 / 265, 23 Speakers)"]
        GOLD --> LORA["PhoASR LoRA v1 -> v2 (Noise+Dist+Pitch Aug)\nMerged FP32 Weights"]
        GOLD & SEED["seed.csv + hospital_map.json + 125 OOD"] --> NLU2["PhoBERT NLU v2 (underthesea, Optuna 10 trials, thr=0.35)"]
        RESP["83 Audited Responses + 147 Escort Lines"] --> CACHE["pregen.py -> VieNeu ONNX fp32 -> data/tts_cache/ (.wav)"]
    end

    subgraph T3["Track 3: RL Navigation & OOD Generalization"]
        PYSIM["Stage 1: 2D Python Sim + Skill Drills (hospital_env_engage_v3.py)"] --> R11["PPOHospital-EngageV3_round11c_59d.pt"]
        R11 & YFT & TWINS5 & LORA & NLU2 & CACHE --> GDTR["Stage 2: Godot 4.7.2 Lockstep PPO (train_godot_v3.py, Round 12)"]
        GDTR --> BESTPT["PPOHospital-EngageV3_best.pt (u52, +25.9 Score)"]
        BESTPT --> EXP01["EXP-01 OOD Test Hospital (room_test.tscn): Zero-Shot vs 30-Shot Adaptation"]
    end
```

---

## 6. Cross-Domain Quantitative KPI Scorecard

Every number below is directly verified in the domain reports [`01`](01_VISION_AND_IDENTITY.md)–[`05`](05_DIGITAL_TWIN_3D_SIM.md):

| Subsystem | Model / Component | Primary Benchmark Scope | Verified Headline Result |
| :--- | :--- | :--- | :--- |
| **Object Detection** | `YOLO26n` v6 Golden (17 classes) | `884` golden frames (`3,082` CVAT boxes), RTX 3050 | **`92.63%` mAP@50**, `95.13%` Prec, `87.57%` Rec, **`5.38 ms`** (~186 FPS) |
| **Identity Re-ID** | `YuNet` + `OSNet x0.25` (dual-cam) | 10 NPCs (`1,120` frames) + 5 live Godot escort runs | **`99%`** 2-frame escort Rank-1 (`88%` TAR @ `FAR<=1%`); wrong lock dropped `1–49% → 0–9%` |
| **3D Twin Sim↔Real** | `ha_v2` & `thuan v7` twins (11-way gallery) | `60` real photos × `330` Godot frames (`1–5 m × 6` views) | **`ha_v2`:** `1.70 px` VH, `2.14 mm` ICP, **`100%` OSNet `S→R`** (`0.33%` FAR); **`thuan`:** `0.402 mm` neck gap, **`100%` SFace `S→R`** (`92.3%` `R→S`) |
| **Speech Recognition** | `PhoASR-whisper-small` LoRA v2 | Held-out Gold Test (`N=265`, 5 unseen speakers, FP16 RTX 4060) | **`1.87%` WER** (`clean_1m`), **`2.28%`** (`20dB`), **`11.05%`** (`babble_10dB_2m`, down from `40.78%` Base); 4-Fold v1 CV **`4.38% ± 2.37%`** |
| **Intent NLU** | `PhoBERT-base-v2` v2 + `emergency_rule` | Held-out Gold Test (`N=265`, 5 LoRA v2 tiers, `thr=0.35`) | **`99.25%` Acc / `99.35%` F1** (`GT`), **`98.87%`** (`clean_1m`), **`93.21%`** (`10dB` babble); 5-Fold CV **`99.33% ± 0.51%`** clean |
| **TTS & E2E Voice** | `VieNeu-TTS v3 Turbo` ONNX + Policy | 83 response roundtrip + 40-ep E2E batch + `N=265` v2 E2E | **`2.2%`** norm roundtrip WER; **`1–3 ms`** cache hit; **v2 E2E policy `99.62%`** (`562.8 ms` @ `clean_1m`, `93.21%` @ `10dB`) |
| **RL Locomotion & HRI** | `PPOHospital-EngageV3_best.pt` (`59-D`) | Round 12 seen Godot (`T0`, `6×480s`) + `EXP-01` OOD (`T4`, `6×480s`) | **Round 12:** `+0.4 →` **`+25.9` score**, **`2.83`** helped/shift; **`EXP-01` `30-shot`:** `T4` `-5.00 →` **`+4.62`**, `T0` **`+51.83`** backward transfer (`2.33` helped, `27.67→3.00` wasted ask) |
| **Automated Test Suite** | Root + `sim_vision/python/tests/` | Full `pytest` suite (`antigravity` post-audit commit `025b523`) | **`425 passed, 1 skipped` (`426` collected, `0` failures)** |

---

## 7. Cross-Cutting Integration Findings & System Trade-Offs

1. **Where End-to-End Latency Actually Lives (`03` + `04`):**
   - Cached TTS (`2–3 ms`, `0.2%`) and MLP RL (`< 1 ms` per `200 ms` step) are essentially free. Over **`90%` of spoken turn latency sits in Whisper autoregressive decoding** (`1,122 ms` mean FP32 on CPU/MPS in Phase-1 batch → cut to **`433–663 ms`** on CUDA FP16 with `use_cache=True` + `max_new_tokens=64`).
2. **Real-World Domain Overfitting Found via Twin Benchmarks (`01` + `05`):**
   - On `ha_3a` outdoor alley photos, `OSNet x0.25` transferred at `100% Sim→Real Rank-1`, proving our 3D twin textures look realistic to Re-ID. However, **fine-tuned `YOLO26n` collapsed to `3.3%` recall outdoors vs `100.0%` for COCO-pretrained `YOLO26n`** (`ha_v2` diagnosis) — showing the detector memorized synthetic hospital walls/floors.
3. **Single-Building RL Over-Specialization & Rapid Recovery (`02` + `05`):**
   - Stage-2 Godot fine-tuning on `room.tscn` alone (`T0`) produced `+25.9` in-distribution score but caused `-57.1%` zero-shot throughput loss on unseen `room_test.tscn` (`T4`), whereas **just 30-shot adaptation (`65.5k` steps)** on `T4` both beat `PPO-Sim` (`+4.62 vs +0.64`) and repaired `T0` wasted-ask loops (`27.67 → 3.00`).
4. **Repository Branch & Asset Integration Status (`03` + `05`):**
   - **ASR branch gap:** `antigravity` already has `PhoBERT NLU v2` wired (`d04e61f`) and `models/PhoASR-whisper-small-hospital-merged/` (`967 MB`) on local disk, but [`sim_vision/python/voice/transcriber.py`](../../../sim_vision/python/voice/transcriber.py) still awaits merging the CUDA FP16 LoRA-v2 defaults from `feat/asr-v1-integration`.
   - **Layout JSON gap:** [`room.tscn`](../../../sim_vision/godot/scenes/room.tscn) now holds `Patient_07..09` (`Nhat_sgod`, `Thuan`, `Ha`), whereas [`hospital_layout.json`](../../../src/training/hospital_layout.json) still reflects `Patient_01..06` until `export_nav_layout.gd` is re-run.

---

## 8. System-Level Supervisor Q&A (Defense Preparation)

<details>
<summary><strong>Q1: Why build a 4-microservice WebSocket architecture instead of one monolithic Python script or an end-to-end Vision-Language-Action (VLA) model?</strong></summary>

- **Dependency & Hardware Isolation:** `VieNeu-TTS` requires torch-free ONNX (`.venv-tts`), while `YOLO26n`, `PhoASR`, `PhoBERT`, and `PPO` run PyTorch (`MPS`/`CUDA`). Decoupling over localhost JSON WebSockets lets each server run at its natural frequency (`5–30 Hz` vision, `5 Hz` RL, on-demand STT/TTS) and swap models (`--nlu rule|phobert`, `--policy v2|v3`, `--no-reid`) cleanly via CLI flags.
- **Safety & Interpretability:** Unlike an opaque VLA model, every decision has inspectable intermediate outputs: 17-class boxes, `cos >= 0.75` Re-ID match, explicit `intent` confidence, deterministic `hospital_map.json` slots, and zero-hallucination closed replies.

</details>

<details>
<summary><strong>Q2: What happens if any single microservice crashes or lags during a live hospital run?</strong></summary>

- **Deterministic Lockstep & Graceful Fallbacks:** In lockstep training/eval, [`SimClock`](../../../sim_vision/godot/scripts/sim_clock.gd) holds ticks up to `30 s` so slow frames never cause timing drift. At inference time: (1) If `YOLO` is disconnected or `depth` fails, safety penalties/zero boxes hold conservatively; (2) If `STT` times out (`10 s`), `DialogueManager` displays `Subtitle.SORRY` and unlocks; (3) If `TTS` fails (`8 s`), `_speak_failed()` displays a `4.0 s` subtitle fallback (`LINE_SUBTITLE_S = 3.5 s` for announcer) so escorting never freezes; (4) If `train_godot_v3.py` child instances crash, respawns are bounded by `--max-restarts 8` with clean `wait/kill` teardown.

</details>

<details>
<summary><strong>Q3: How do you prove the robot does not cheat with ground-truth simulator coordinates?</strong></summary>

- Verified by [`tests/test_disconnection_pure_vision.py`](../../../tests/test_disconnection_pure_vision.py) and [`train_env.gd`](../../../sim_vision/godot/scripts/train_env.gd): the `gt` dictionary sent by `train_env.gd` is consumed **strictly server-side by [`godot_reward.py`](../../../src/training/godot_reward.py)** for training rewards and eval logging. `rl_policy_server.py` (`59-D`) receives only camera YOLO/YuNet/OSNet detections, `15`-ray `86.4°` depth, odometry velocity, and STT voice signals.

</details>

<details>
<summary><strong>Q4: How does the system balance biometric privacy with multi-camera patient tracking?</strong></summary>

- `yolo_server.py` is stateless and persists zero images or embeddings to disk (`INFO` logs even suppress raw user transcripts in `stt_server.py` and `tts_server.py`). Patient `512-D` OSNet templates exist strictly inside Godot session RAM (`PatientIdentity`, max `8` templates) and are destroyed immediately by `reset()` at escort completion (aligned with Decree 13/2023).

</details>

<details>
<summary><strong>Q5: If deploying onto a real mobile robot chassis tomorrow, what are the top 3 hardware-transfer gaps?</strong></summary>

1. **YOLO Outdoor/Background Replay:** Retrain `YOLO26n`/`YOLO26s` mixing COCO/CrowdHuman real human photos with hospital renders to fix the `3.3%` outdoor `ha_3a` recall drop (`01` §6).
2. **Multi-Layout Stage-2 RL + Monocular/RGB-D Depth:** Replace Godot's `15`-ray `86.4°` sector depth with hardware **RealSense / Depth Anything V2** sectors and train `train_godot_v3.py` jointly across multiple hospital floorplans (`room.tscn` + `room_test.tscn`) to eliminate `-57.1%` zero-shot layout drop (`02` §8).
3. **Merge LoRA v2 FP16 STT on `antigravity` & Acoustics:** Cherry-pick `feat/asr-v1-integration`'s FP16 `transcriber.py` onto `antigravity` so live Godot uses `11.05%` `10 dB` noisy ASR (`562.8 ms` E2E), plus add child speech and hardware microphone array DOA (`03` §7).

</details>

---

## 9. Master Navigation Index

- **Domain Reports Catalog:** [`docs/reports/README.md`](../README.md)
  - [`01_VISION_AND_IDENTITY.md`](01_VISION_AND_IDENTITY.md) — `YOLO26n` 17-class, `YuNet + OSNet x0.25`, `SFace` (eval-only), `PatientIdentity`, `BUG-02`
  - [`02_RL_NAVIGATION_AND_ENGAGEMENT.md`](02_RL_NAVIGATION_AND_ENGAGEMENT.md) — PPO `31-D → 59-D`, `local_memory.py`, Round 12 Godot, `EXP-01` generalization, `BUG-01`
  - [`03_ASR_AND_NLU.md`](03_ASR_AND_NLU.md) — `PhoASR-whisper-small` LoRA v1/v2, `PhoBERT-base-v2`, `emergency_rule`, 20-intent CV & Optuna
  - [`04_TTS_AND_DIALOGUE.md`](04_TTS_AND_DIALOGUE.md) — `VieNeu-TTS v3` ONNX, `MOSS` codec, 83-response policy, `hospital_map.json`, Godot HRI FSMs
  - [`05_DIGITAL_TWIN_3D_SIM.md`](05_DIGITAL_TWIN_3D_SIM.md) — 4-tier NPCs, smartphone carving/skinning, 5 wired twins, `SimClock`, `room.tscn` vs `room_test.tscn`
- **Project Governance, Audit & Entrypoints:**
  - [`run_simulation.py`](../../../run_simulation.py), [`run_dashboard.py`](../../../run_dashboard.py), [`src/training/train_godot_v3.py`](../../../src/training/train_godot_v3.py)
  - [`../shared/AUDIT_FULL_CODEBASE.md`](../../shared/AUDIT_FULL_CODEBASE.md), [`../README.md`](../../README.md), [`../PURPOSE.md`](../../PURPOSE.md), [`../OVERVIEW.md`](../../OVERVIEW.md)
  - [`../../experiments/results/README.md`](../../../experiments/results/README.md), [`../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](../../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md), [`../bugs/README.md`](../../bugs/README.md)
