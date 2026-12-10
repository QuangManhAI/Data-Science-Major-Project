# Living Project Overview & 4-Track Roadmap

- **Motivation/Background**: Robo-helper-in-Hospital spans four tightly coupled engineering subsystems (Vision/ReID, Vietnamese Voice/NLU/TTS, RL Engage V3 + Sim-to-Real, and Digital Twin 3D Environments), requiring a single living roadmap that connects code modules, trained artifacts, and active plans.
- **Purpose**: Index all four project tracks, technical specifications, active experiments, bug records, and known constraints for **Robo-helper-in-Hospital**.
- **Overview Pipeline**: Synthesizes current runtime ground truth from `sim_vision/`, `src/`, `experiments/`, and active design specifications (`RL_V3_DESIGN.md`, `VISION_UPGRADE_PLAN.md`, `UPGRADE_HRI_PLAN.md`, `EXP_01`).
- **Detailed Plan**: §1 Project Summary; §2 Technical Blueprint; §3 Engineering Tracks & Living Specs; §4 Active Experiments & Bug Tracker; §5 Known Constraints & Pitfalls.
- **References**: [`PURPOSE.md`](PURPOSE.md), [`README.md`](README.md), [`RL_V3_DESIGN.md`](RL_V3_DESIGN.md), [`VISION_UPGRADE_PLAN.md`](VISION_UPGRADE_PLAN.md), [`UPGRADE_HRI_PLAN.md`](UPGRADE_HRI_PLAN.md), [`experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md), [`shared/AUDIT_FULL_CODEBASE.md`](shared/AUDIT_FULL_CODEBASE.md).
- **Created**: 2026-09-06T21:05:00+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

[STATUS: ACTIVE]

## 1. Project Summary

- **Project Name:** Robo-helper-in-Hospital
- **Target Domain:** Embodied Robotics Simulation (Godot 4.7.2) · Computer Vision & ReID · Vietnamese Speech/NLU/TTS · Continuous Reinforcement Learning (PPO)
- **Primary Goal:** Validate an offline Vietnamese hospital assistant robot that actively locates, engages, identifies, converses with, and escorts patients across a 3-floor hospital using a `59-D` Engage V3 PPO policy (`4-D` continuous control) and decoupled perception/voice microservices (see [`PURPOSE.md`](PURPOSE.md#4-locked-objective)).

---

## 2. Technical Blueprint

- **Datasets & Voice Assets:**
  - Vietnamese hospital inquiry voice dataset: `1,669` standardized `16 kHz` mono WAV clips across 22 speakers (`data/processed/manifest.csv` + `data/processed/wav/`, analyzed in [`VOICE_DATASET_EDA.md`](VOICE_DATASET_EDA.md) and scripted in [`kich_ban_thu_am.md`](kich_ban_thu_am.md)).
  - NLU intent dataset (`20` classes) generated from seed templates + [`hospital_map.json`](../sim_vision/python/voice/hospital_map.json) under `data/nlu/`.
- **Model Architectures & Weights:**
  - **Vision & ReID (`:8765`):** `YOLO26n` 17-class (`yolo26n_hospital_robot_best_map92.6.pt`, [`classes_17.json`](../sim_vision/python/classes_17.json)) + `YuNet` (`face_detection_yunet_2023mar.onnx`) + `OSNet x0.25` MSMT17 (`osnet_x0_25_msmt17.pth`); `SFace` retained for evaluation only ([`identity/models.py`](../sim_vision/python/identity/models.py)).
  - **Voice & NLU (`:8766`):** Fine-tuned `PhoASR-whisper-small` (`models_finetuned/phoasr_small_hospital_best/`) + `PhoBERT-base-v2-hospital-nlu` (`--nlu phobert`, with `models/VnCoreNLP/`) or rule-based NLU (`--nlu rule`, default).
  - **TTS (`:8767`):** `VieNeu-TTS v3 Turbo` ONNX (`models/Vie-neu-v3-turbo/onnx_update/`) + `MOSS-Audio-Tokenizer-Nano-ONNX` + pre-generated cache (`data/tts_cache/`).
  - **RL Policy (`:8768` / `:8770`):** [`PPOHospitalAgent`](../src/models/ppo_agent.py) (`59-D` observation using 5-sector `86.4°` HFOV / `4.0 m` depth + `4-D` continuous action `[v, omega, head_pitch, ask]`; checkpoint `experiments/checkpoints/PPOHospital-EngageV3_best.pt`).
- **Evaluation Metrics:**
  - RL / Simulation: `episode_score`, `helped/ep`, `collisions/ep`, `stagnation/ep`, `ask_wasted/ep`, `reengaged/ep`, `Transfer Ratio`, `Forgetting Δ_ID`.
  - ASR / NLU / Identity: `WER`, `CER`, `RTF`, sentence accuracy, intent accuracy, ReID Rank-1 / false-match rate.
- **Infrastructure & Environment:** Godot `4.7.2` (standard), Python `3.11–3.12`, OpenJDK `8/17`, single-workstation offline execution (Windows NVIDIA CUDA or macOS Apple Silicon MPS/CPU).

---

## 3. Engineering Tracks & Living Specifications

| Track | Focus Area | Primary Code & Specs | Current Status |
| :--- | :--- | :--- | :--- |
| **Track 1: Vision & Identity** | 17-class `YOLO26n`, `YuNet` + `OSNet x0.25` patient lock, front/rear camera overlay, Sim-to-Real upgrade roadmap | [`sim_vision/python/yolo_server.py`](../sim_vision/python/yolo_server.py), [`detector.py`](../sim_vision/python/detector.py), [`identity/`](../sim_vision/python/identity), [`VISION_UPGRADE_PLAN.md`](VISION_UPGRADE_PLAN.md), [`sim_vision/reports/identity_eval.md`](../sim_vision/reports/identity_eval.md) | **Active** (Upgrade plan drafted) |
| **Track 2: Voice, NLU & TTS (HRI)** | `PhoASR-whisper-small` fine-tuning, `PhoBERT-base-v2-hospital-nlu` + rule NLU, `VieNeu-TTS` ONNX, robot arms, `RobotAnnouncer`, `EscortMonitor` | [`sim_vision/python/voice/`](../sim_vision/python/voice), [`nlu/`](../sim_vision/python/nlu), [`tts/`](../sim_vision/python/tts), [`escort_lines.json`](../sim_vision/godot/data/escort_lines.json), [`UPGRADE_HRI_PLAN.md`](UPGRADE_HRI_PLAN.md) | **Active** (Partially superseded on RL hold logic by V3) |
| **Track 3: RL Engage V3 & Sim-to-Real** | `59-D -> 4-D` PPO (`HospitalEngageV3Env`), Godot lockstep training (`train_godot_v3.py`), OOD generalization (`room_test.tscn`) | [`RL_V3_DESIGN.md`](RL_V3_DESIGN.md), [`src/training/hospital_env_engage_v3.py`](../src/training/hospital_env_engage_v3.py), [`src/training/train_godot_v3.py`](../src/training/train_godot_v3.py), [`experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md) | **Active** (Round 12 + EXP-01 completed) |
| **Track 4: Digital Twin NPCs & 3D Hospital** | 3-floor hospital scenes (`room.tscn`, `room_floor2.tscn`, `room_floor3.tscn`), OOD `room_test.tscn`, 3D NPC scan pipeline, Gradio dashboard | [`sim_vision/godot/scenes/`](../sim_vision/godot/scenes), [`sim_vision/python/identity/scan/`](../sim_vision/python/identity/scan), [`src/ui/rl_dashboard.py`](../src/ui/rl_dashboard.py), [`run_dashboard.py`](../run_dashboard.py) | **Active** |

*(Phase and session status templates remain available in [`phases/README.md`](phases/README.md) and [`progress/README.md`](progress/README.md) for future milestone branches.)*

---

## 4. Active Experiments, Results & Bug Tracker

- **Experiment Registry:** [`docs/experiments/README.md`](experiments/README.md)
  - [`EXP-01`](experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md) — Zero-Shot & Few-Shot Generalization on 3-floor OOD `room_test.tscn` (`Completed`).
- **Consolidated Results Index:** [`experiments/results/README.md`](../experiments/results/README.md) (`rl_hospital/`, `engage_v3_eval.*`, `godot_eval_20261111_052638/`, `asr_summary.json`, `baseline_phoasr_*`, `ft_best_*`).
- **Bug Post-Mortems:** [`docs/bugs/README.md`](bugs/README.md) (`BUG-01`, `BUG-02`, `BUG-03`).
- **Codebase Audit:** [`docs/shared/AUDIT_FULL_CODEBASE.md`](shared/AUDIT_FULL_CODEBASE.md).

---

## 5. Known Constraints & Pitfalls

- **Python & Dependency Compatibility:** Python `3.11–3.12` required (`3.13` unsupported by `vieneu` / ONNX deps); `tts_server.py` uses isolated `.venv-tts` (`vieneu==3.8.3`).
- **VnCoreNLP & `JAVA_HOME`:** `--nlu phobert` requires OpenJDK `8/17` with `JAVA_HOME` configured; [`sim_vision/python/nlu/config.py`](../sim_vision/python/nlu/config.py) defaults `DEFAULT_JAVA_HOME` to macOS Homebrew if `JAVA_HOME` is unset.
- **Godot Binary & Lockstep Rendering:** Godot `4.7.2` (standard) is required; batch/lockstep camera rendering needs Vulkan/Metal GPU access (or `--headless` only where rendering isn't asserted). Set `GODOT_BIN` on Windows/Linux if not in `PATH`.
- **Single-Env VRAM Limits:** `train_godot_v3.py --envs 3 --eval-envs 1` spawns 4 YOLO+ReID servers + 4 Godot instances concurrently; reduce `--envs` on 8 GB VRAM laptops to avoid contention.
- **Mock Map & Biometric Privacy:** [`hospital_map.json`](../sim_vision/python/voice/hospital_map.json) is a simulated hospital map (`"is_mock": true`); face/ReID embeddings exist strictly in RAM per shift and are never persisted to disk.
