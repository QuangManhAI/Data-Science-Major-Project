# Mermaid Diagrams Pack — Robo-helper-in-Hospital (Ready for `mermaid.live`)

- **Purpose**: Tổng hợp toàn bộ sơ đồ Mermaid từ các báo cáo kỹ thuật (`00`–`05`, `docs/progress/audio_data_mining/`, và `ASR_NLU_V2_E2E_REPORT.md`) tương ứng trực tiếp với các slide trong [`00_TECHNICAL_DEEP_DIVE_SLIDES_VI.html`](00_TECHNICAL_DEEP_DIVE_SLIDES_VI.html). Bạn có thể copy từng block `mermaid` vào [mermaid.live](https://mermaid.live/) để xuất PNG/SVG độ phân giải cao.
- **Created**: 2026-12-18T08:55:00+07:00

---

[STATUS: ACTIVE]

## 1. Slide 02 — Microservice Architecture & `SimClock` Lockstep (`00_END_TO_END_PROJECT_FLOW.md`)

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
        STT["STT+NLU Server (:8766)\nPhoASR LoRA v2 + emergency_rule + underthesea/PhoBERT v2 + Policy"]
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

## 2. Slide 04 — RL 2-Stage Training Pipeline (`02_RL_NAVIGATION_AND_ENGAGEMENT.md`)

```mermaid
flowchart TB
    subgraph S1["Stage 1: Fast 2D Python Pre-Training & Drills"]
        PYENV["hospital_env_engage_v3.py (700s shift)\n+ local_memory.py + pinhole/ray depth"]
        TEACH["Teacher + Skill Drills (train_engage_v3_skills.py)\nWalk-up | Exit Crowd | Patient Lag Recovery"]
        PYCKPT["PPOHospital-EngageV3_round11c_59d.pt\n(59-D -> 4-D)"]
        PYENV & TEACH --> PYCKPT
    end

    subgraph S2["Stage 2: Godot 4.7.2 Lockstep Direct PPO (:8770)"]
        GD["Godot 3-Floor Env (room.tscn / room_test.tscn)\nReal YOLO26n (:8781+) + YuNet/OSNet + Voice Stack"]
        REW["godot_reward.py + local_memory.py\n(Exact shared 59-D Obs Builder)"]
        TR["train_godot_v3.py\nAdamW lr=5e-5, rollout=4096, clip=0.15, KL<=0.02"]
        BEST["PPOHospital-EngageV3_best.pt (u52)"]
        PYCKPT -- "Warm-start weights" --> TR
        GD <--> REW <--> TR --> BEST
    end

    subgraph S3["Stage 3: Live Deployment & EXP-01 / EXP-02 Eval"]
        POL["rl_policy_server.py (:8768)\nDisambiguates 21-D V2 / 31-D Legacy / 59-D V3"]
        BEST --> POL <--> GD
    end
```

---

## 3. Slide 07 — Dual-Camera Vision & Patient Re-ID (`01_VISION_AND_IDENTITY.md`)

```mermaid
flowchart LR
    subgraph GD["Godot 4.7.2 Dual Cameras (640x480 JPEG, Q=0.8)"]
        FC["Front Camera (5-30 Hz)"]
        RC["Rear Camera (10 Hz, Escort Only)"]
    end

    subgraph PY["yolo_server.py (:8765, Latest-Frame Queue + Lock)"]
        DEC["YoloDetector (YOLO26n 17-Class)\nMPS / CUDA / CPU"]
        REID["ReidAugmenter (Stateless)\ntrack: OSNet x0.25 512-D\nenroll: + YuNet Face Check"]
    end

    subgraph TRACK["patient_identity.gd (Per-Session RAM Gallery, MAX=8)"]
        ENR["Enroll Gate: face=true & speaker DOA"]
        M1["Tier 1: Appearance\ncos >= 0.75 & margin >= 0.05"]
        M2["Tier 2: Spatial Continuity\nsame cam <= 0.6s, cos >= 0.65"]
        M3["Tier 3: Close Fallback (<1.3m)\nh >= 0.80, cos >= 0.50"]
        UPD["Online Gallery Update\n(solo frame, cos >= 0.86 / 0.72)"]
    end

    FC & RC -- "JSON + jpeg_b64" --> DEC --> REID
    REID -- "detections + emb_b64 + face" --> ENR & M1
    M1 -- miss --> M2 -- miss --> M3
    M1 & M2 --> UPD
    ENR -. "reset() wipes RAM" .-> UPD
```

---

## 4. Slide 08A — Audio Medallion Data Cleaning Pipeline (`05_GEMINI_SILVER_RELABELING.md`)

```mermaid
flowchart TD
    A["1,553 Bản ghi Âm thanh Thô Ban đầu (collection_phase_audit_1553)"] --> B["Cách ly Rủi ro & Tách Nguồn"]
    B --> Q1["70 mẫu F30_05 rút quyền -> quarantine/withdrawn"]
    B --> Q2["10 mẫu Nu_C01..10 trùng MD5 -> quarantine/duplicates"]
    B --> S1["351 tệp synthetic_voice (7 giong_clone + 344 VC pikachu, Chỉ Train)"]
    B --> R1["1,466 mẫu Giọng thật Tầng Silver (5 bước DSP, 0.20s pad)"]

    R1 --> T1["Chạy PhoASR-whisper-small hậu DSP để Triage tự động"]
    T1 --> N486["486 mẫu Rủi ro cao (484 needs_relabel + 2 suspect_corrupt)"]
    T1 --> L980["980 mẫu likely_clean"]

    N486 --> B20["Benchmark 20 mẫu -> Phát hiện lỗi cắt đuôi EOF (-0.3~0.5s)"]
    B20 --> W1["Neon (+1.0s pad) 25 shard + Leo thang Carbon 126/486 mẫu (9 shard)"]
    W1 --> QA50["Kiểm định Mù 50 mẫu (25 low word_sim < 0.75 + 25 high >= 0.85) -> 50/50 (100%)"]
    QA50 --> P1["65 human_verified=1 (50 QA50 + 15 Gold20) + 421 ai_verified_silver"]

    L980 --> L250["250 mẫu PhoASR wer_vs_script > 0"]
    L980 --> L730["730 mẫu PhoASR wer_vs_script == 0.00 (Đồng thuận kép Kịch bản = PhoASR)"]

    L250 --> W250["Neon (+1.0s pad) 250/250 + Carbon 5 mẫu -> 85/250 ca sửa thực -> +250 ai_verified_silver"]
    L730 --> SP30["Rút ngẫu nhiên 30 mẫu: Neon 30/30 MATCH + Con người 30/30 CONFIRMED (100%)"]
    SP30 --> P30["+30 human_verified=1"]
    SP30 --> P700["700 mẫu còn lại -> consensus_verified_silver (wer=0.00)"]

    P1 --> DONE["Hoàn tất 1,466/1,466 Silver: 95 human_verified=1 + 671 ai_verified_silver + 700 consensus_verified_silver"]
    W250 --> DONE
    P30 --> DONE
    P700 --> DONE
    DONE --> GOLD["Bước tiếp theo: Phase IV Chia Gold Train / Val / Test (Tách physical_speaker_id)"]
```

---

## 5. Slide 08B — `PhoASR LoRA v2` Noise + Distance + Child Aug Training (`08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md`)

```mermaid
flowchart TD
    G["Gold Bundle (946 Train / 255 Val / 265 Test) -> Zero Speaker Overlap"] --> SPLIT["Tách nguồn theo physical_speaker_id"]
    SPLIT --> AUG["Dataset Động On-the-Fly Mỗi Epoch (Chỉ trên 13 Người Train)"]
    AUG -->|"35%"| C["Clean 1.0 m (Giữ neo 1.87% WER)"]
    AUG -->|"45%"| B["Babble (4-6 người Train khác) 5-20 dB SNR + Distance 0.8-2.5 m"]
    AUG -->|"20%"| K["Child/Accent Shift (+2.5..+4.5 semitones, speed 0.94-1.06x)"]
    C & B & K --> TR["Seq2SeqTrainer FP16 (LoRA r=32, a=64, 2-stage LR 3.5e-4 -> 1.5e-4)"]
    SPLIT --> VAL["Val Kết Hợp: 255 Clean + 255 Babble-10dB-2m (0.5 Clean + 0.5 Noisy)"]
    TR -->|"Chọn Best Checkpoint theo Composite WER (8.19%)"| M2["Merge FP32 -> PhoASR-whisper-small-hospital-merged"]
    M2 --> TEST["Kiểm định Cuối: Test 265 x 4 Điều kiện + Breakdown Phuong_Uyen_Nu_10"]
```

---

## 6. Slide 09 — End-to-End Voice ASR + Safety NLU + Policy Flow (`ASR_NLU_V2_E2E_REPORT.md`)

```mermaid
flowchart TD
    A["Microphone / Godot NPC WAV (16 kHz Mono)"] --> B["audio_sim.py: Suy hao khoảng cách (1-3m) + Hospital Babble Noise"]
    B --> C["STT: PhoASR LoRA v2 Merged (CUDA FP16, use_cache=True, max_new_tokens=64) - voice/transcriber.py"]
    C --> D["Chuẩn hóa & Tách từ: voice/text_norm.py + nlu/segment.py (underthesea, 0 Java)"]
    D --> E1["Luật khẩn cấp: nlu/nlu.py::emergency_rule (ưu tiên 100% cap_cuu)"]
    D --> E2["Slot Extractor: nlu/slots.py (room, department, floor từ hospital_map.json)"]
    E1 -->|"Khớp từ khóa khẩn cấp"| F["Dialogue Policy: nlu/policy.py::decide (thresh=0.35)"]
    E1 -->|"Không khớp khẩn cấp"| G["NLU Classifier: PhoBERT NLU v2 (20 intents, CUDA) - nlu/phobert_intent.py"]
    G --> F
    E2 --> F
    F -->|"action: emergency / guide / answer / clarify / call_staff / refuse / repeat / adjust"| H["Godot Navigation & RL Engagement (rl_policy_server.py) + TTS: VieNeu-TTS v3 Turbo (tts/tts_engine.py)"]
```

---

## 7. Slide 10 & Slide 11 — Godot HRI State Machine (`04`) & 3D Digital Twin Reconstruction (`05`)

### 7A. Godot HRI & `EscortMonitor` (`04_TTS_AND_DIALOGUE.md`)
```mermaid
stateDiagram-v2
    [*] --> SEARCH
    SEARCH --> APPROACH : "Patient detected"
    APPROACH --> ARRIVED : "dist <= 2.0m (TALK_TRIGGER_DIST)"
    ARRIVED --> LISTEN : "talk_started (v=0, omega=0, mutex lock)"
    LISTEN --> THINK : "utterance_finished -> STT (:8766, T=10s)"
    THINK --> RESPOND : "_on_transcript + Policy -> TTS (:8767, T=8s)"
    THINK --> ARRIVED : "STT timeout/err -> Subtitle.SORRY"
    RESPOND --> LISTEN : "action==clarify & count<2"
    RESPOND --> ARRIVED : "RobotVoice done OR TTS fallback (4.0s subtitle)"

    state EscortMonitor {
        [*] --> OK
        OK --> FAR : "dist > 2.8m for 1.5s"
        FAR --> OK : "dist <= 2.0m"
        FAR --> ASK : "RL V3 a[3]>0.5 (auto_ask=false)"
        ASK --> OK : "tiep_tuc / dan_duong"
        ASK --> REST : "dung_lai (min 4.0s)"
        REST --> OK : "dist <= 2.0m / timeout 20s"
        ASK --> ENDED : "cam_on / 2x unclear / max 3 asks"
    }
```

### 7B. Smartphone-to-Godot 3D Reconstruction (`05_DIGITAL_TWIN_3D_SIM.md`)
```mermaid
flowchart TB
    subgraph A["Stage A: 3D Head (<name>_1.mp4)"]
        A1["extract_frames.py (--win 5, >=150f)"] --> A2["photogrammetry.swift\nApple Object Capture (full)"]
        A2 --> A3["usdz_to_obj.py (4K UV)\n-> scan_to_tu.py (TU fit <=0.20mm)"]
        A3 --> A4["fix_eyes.py + project_frames.py\n(EAR blink filter, UV >=75%)"]
        A4 --> A5["make_npc_heads_tu.py --scan\nnpc_heads_scan/<id>.{json,png}"]
    end

    subgraph B["Stage B: 3D Body & Rig (<name>_2.mp4)"]
        B1["extract_frames.py (--win 7, >=150f)\n+ person_masks.swift (Apple Vision 100%)"] --> B2["photogrammetry.swift\n+ export_rb_pose.gd (human_m06 81 bones)"]
        B2 --> B3["carve_body.py\n(Nelder-Mead intrinsics, <=5.0 px err)"]
        B3 --> B4["reconstruct_gaps.py (4.5mm SDF cap VH)\n+ clean_zone_texture() + trim_floor_rim()"]
        B4 --> B5["scan_body.py: Head-Body ICP (<=5.0mm)\n+ 20-bone FK Skinning -> npc_bodies_scan/"]
    end

    subgraph C["Stage C: Godot 4.7.2 Runtime & Validation"]
        C1["npc_face.gd: attach_body_scan()\n+ _attach_head_on_body_scan() + Skirt Blend"]
        C2["SimClock Lockstep + Robot 15-Ray Depth\n+ TrainEnv (:8770) + Preview/Bench (SS=2)"]
        A5 & B5 --> C1 --> C2
    end
```
