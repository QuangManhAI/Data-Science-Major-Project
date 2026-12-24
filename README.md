# Robo-helper-in-Hospital

- **Motivation/Background**: Robo-helper-in-Hospital is an offline-first Vietnamese hospital guide robot research platform combining 3D simulation in Godot 4.7.2, 17-class hospital object detection and person re-identification, fine-tuned Vietnamese speech recognition/NLU/TTS, and continuous Engagement V3 PPO reinforcement learning.
- **Purpose**: Serve as the central repository entry point, architecture map, service port reference, setup guide, and execution manual.
- **Overview Pipeline**: Runs modular localhost WebSocket microservices (`YOLO+ReID`, `STT+NLU`, `TTS`, `RL Policy`, and optional `Godot RL Trainer`) orchestrated by `run_simulation.py`, alongside a Gradio telemetry dashboard (`run_dashboard.py`) and reproducible script-only RL/ASR training in `src/` and `scripts/`.
- **Detailed Plan**: §1 Architecture & Service Map; §2 Repository Layout; §3 Setup & Models; §4 Running Simulation, Dashboard & RL Training; §5 Speech-to-Text (ASR) & NLU Pipeline; §6 Testing & Verification; §7 Governance.
- **References**: [`agents/README.md`](agents/README.md), [`docs/README.md`](docs/README.md), [`SETUP.md`](SETUP.md), [`SETUP_FROM_HF.md`](SETUP_FROM_HF.md), [`pyproject.toml`](pyproject.toml), [`requirements.txt`](requirements.txt).
- **Created**: 2026-07-25T00:00:00+07:00
- **Last Updated**: 2026-12-23T11:30:00+07:00

---

[STATUS: ACTIVE]

> **Tìm code nhanh:** [docs/CODE_MAP.md](docs/CODE_MAP.md)

## 1. Architecture Overview & Service Port Map

Robo-helper-in-Hospital connects a **Godot 4.7.2** 3-floor 3D hospital simulation ([`sim_vision/godot/`](sim_vision/godot)) to decoupled local Python AI microservices (`127.0.0.1` WebSocket / HTTP):

```mermaid
flowchart LR
    subgraph SIM["3D Simulation (Godot 4.7.2 — sim_vision/godot/)"]
        CAM["Front/Rear Robot Camera<br/>(86.4 deg HFOV + 5-Sector Depth, 4.0 m)"]
        NPC["Hospital NPCs<br/>(1,669 Vietnamese Voice Clips)"]
        CTRL["Robot Locomotion & HRI<br/>(rl_controller.gd / controller.gd)"]
    end

    subgraph VIS["Vision & Identity Server (:8765)"]
        Y["YOLO26 Detector<br/>(T2b -> M2 -> v6 auto-resolve)"]
        ID["YuNet Face + OSNet x0.25 ReID<br/>(SFace eval-only)"]
        Y --> ID
    end

    subgraph VOICE["Voice & NLU Server (:8766)"]
        STT["PhoASR-whisper-small<br/>(phoasr_small_hospital_best)"]
        NLU["NLU Engine<br/>(--nlu rule default / --nlu phobert)"]
        STT --> NLU
    end

    subgraph TTS["TTS Server (:8767)"]
        V["VieNeu-TTS v3 Turbo ONNX<br/>+ MOSS-Audio-Tokenizer-Nano-ONNX"]
    end

    subgraph RL["RL Policy & Training Stack"]
        POL["RL Policy Server (:8768)<br/>PPO Engage V3 (59-D obs -> 4-D action)"]
        TRN["Godot Lockstep Trainer (:8770)<br/>src/training/train_godot_v3.py (+ per-env YOLO :8781+)"]
        DASH["Telemetry Dashboard (:7860)<br/>run_dashboard.py -> src/ui/rl_dashboard.py"]
    end

    CAM -->|"RGB frames"| VIS
    VIS -->|"person boxes (cls 0-1) + ReID + YuNet"| POL
    CAM -->|"5-sector depth + 6-sector mem + state"| POL
    NPC -->|"audio / DOA"| VOICE
    VOICE -->|"intent + reply"| CTRL
    CTRL -->|"speak request"| TTS
    POL -->|"4-D (v, omega, head_pitch, ask)"| CTRL
    TRN -.->|"train / eval episodes"| SIM
    TRN -.->|"checkpoints & metrics"| DASH
```

### Runtime Stack & Localhost Port Map

| Component | Active Models / Specs | Entry Point | Port |
| :--- | :--- | :--- | :---: |
| **Vision & ReID** | YOLO26 three-detector suite from [`ManhQuangAI/Robot-tics`](https://huggingface.co/ManhQuangAI/Robot-tics/tree/main/models/vision_three_detectors) (`detector.py` auto-resolves `T2b.pt` 2-cls real → `M2.pt` 17-cls hybrid → `v6` 17-cls sim [`classes_17.json`](sim_vision/python/classes_17.json); override via `--yolo-model t2b\|m2\|v6`) + `YuNet` face detection + `OSNet x0.25` ReID (`SFace` eval-only) | [`sim_vision/python/yolo_server.py`](sim_vision/python/yolo_server.py) | `8765` |
| **Speech & NLU** | Default auto-discovery: `Gipformer-1.5 INT8` (`models/gipformer15-hospital-v2/`) if present, else `PhoASR-whisper-small` LoRA v2 merged (`models/PhoASR-whisper-small-hospital-merged/`, [`TDV/PhoASR-whisper-small-hospital-vi`](https://huggingface.co/TDV/PhoASR-whisper-small-hospital-vi), fallback `models/finetuned/phoasr_small_hospital_best/`) + `PhoBERT` NLU (`models/PhoBERT-base-v2-hospital-nlu-v3/` → `models/PhoBERT-base-v2-hospital-nlu/` → `models/finetuned/phobert-intent/`, `--nlu phobert` with `VnCoreNLP`/`underthesea`) or rule-based NLU (`--nlu rule`, default) | [`sim_vision/python/voice/stt_server.py`](sim_vision/python/voice/stt_server.py) | `8766` |
| **Speech Synthesis** | `VieNeu-TTS v3 Turbo` ONNX (`onnx_update/`) + `MOSS-Audio-Tokenizer-Nano-ONNX` (with `data/tts_cache/`) | [`sim_vision/python/tts/tts_server.py`](sim_vision/python/tts/tts_server.py) | `8767` |
| **RL Inference** | Engage V3 PPO (`59-D` obs using 5-sector front-camera depth `86.4°` HFOV / `4.0 m` + 6-sector `ObstacleMemory` from 15 depth rays, `4-D` continuous action `[v, omega, head_pitch, ask]`; checkpoint `PPOHospital-EngageV3_best.pt`) | [`sim_vision/python/rl_policy_server.py`](sim_vision/python/rl_policy_server.py) | `8768` |
| **Godot RL Trainer** | Lockstep multi-env PPO training directly in Godot (spawns per-env YOLO servers on `8781+`) | [`src/training/train_godot_v3.py`](src/training/train_godot_v3.py) | `8770` |
| **Telemetry UI** | Gradio dashboard for training curves, checkpoint inspection, and 3D launch | [`run_dashboard.py`](run_dashboard.py) ([`src/ui/rl_dashboard.py`](src/ui/rl_dashboard.py)) | `7860` |

Key engineering guarantees:
- **Script-Only Training:** Maintained RL training and evaluation entry points live in [`src/training/`](src/training) and [`scripts/`](scripts).
- **Full-State Resumability:** Training runs follow [`agents/rules/LOGGING_CHECKPOINT_RULES.md`](agents/rules/LOGGING_CHECKPOINT_RULES.md) with `weights_only=True` safety rules in [`agents/rules/PYTORCH_FRAMEWORK_RULES.md`](agents/rules/PYTORCH_FRAMEWORK_RULES.md).
- **5W1H Empirical Context:** Reported metrics follow [`agents/rules/RESULTS_REPORTING.md`](agents/rules/RESULTS_REPORTING.md).
- **Strict Separation of Governance vs Memory:** Constitutional rules live in [`agents/`](agents/), while living roadmaps, specs, experiments, and bug reports live in [`docs/`](docs/).

---

## 2. Repository Structure

Follows the project layout specification in [`agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md`](agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md):

```text
Robo-helper-in-Hospital/
├── agents/                         # Constitutional AI Governance (rules & templates)
│   ├── README.md                   # Governance navigation guide
│   ├── rules/                      # Binding standards (AGENT_AI, FOLDER_STRUCTURE, MD_CONVENTION, etc.)
│   └── templates/                  # Reusable skeletons (BUG, AUDIT, EXP, PHASE, PROGRESS)
├── docs/                           # Evolving Project Research & Memory
│   ├── README.md                   # Master documentation index
│   ├── CODE_MAP.md                 # Which file and function to open for each feature
│   ├── PURPOSE.md                  # Project brief, success criteria, and boundaries
│   ├── OVERVIEW.md                 # Living roadmap indexing all 4 tracks
│   ├── RL_V3_DESIGN.md             # Active Engage V3 59-D RL design & Round 1-12 results
│   ├── VISION_UPGRADE_PLAN.md      # Sim-to-Real Vision & ReID upgrade blueprint
│   ├── UPGRADE_HRI_PLAN.md         # HRI arms, announcer, monitor, and ReID plan
│   ├── experiments/                # Experiment specs (EXP-01 OOD generalization, etc.)
│   ├── bugs/                       # Bug reports and root-cause analyses
│   ├── shared/                     # Onboarding SOPs, handoff template, codebase audit
│   └── references/                 # Reusable guides (Git/Release, ML Pipeline v4, Optuna)
├── sim_vision/
│   ├── godot/                      # Godot 4.7.2 3-floor hospital & OOD room_test.tscn + GUT tests
│   └── python/                     # Runtime servers: yolo_server, rl_policy_server, voice/, nlu/, tts/, identity/
├── src/
│   ├── models/                     # PPOHospitalAgent actor-critic (ppo_agent.py)
│   ├── training/                   # legacy/ = pre-V2 trainers; active V3 envs & trainers (hospital_env_engage_v3.py, train_godot_v3.py, etc.)
│   ├── ui/                         # Gradio telemetry dashboard (rl_dashboard.py, visual_env_renderer.py)
│   └── utils/                      # Logging & checkpoint utilities (run_logger.py, checkpoint_utils.py)
├── scripts/                        # Manual tools by area: asr/, vision/, rl/, setup/, report/ (see scripts/README.md)
├── configs/                        # Configuration skeleton (config.yaml.example)
├── data/                           # Voice manifest & WAVs (data/processed/wav/), NLU splits, TTS cache (gitignored binaries)
├── models/                         # Local model weights (YOLO26n, identity/, PhoBERT-base-v2-hospital-nlu, VnCoreNLP, VieNeu, MOSS)
├── models/                         # Pretrained & fine-tuned weights (models/finetuned/ holds legacy PhoASR/PhoBERT)
├── experiments/                    # Checkpoints, generalization_test/, results/, train/runs/
├── notebooks/                      # Exploratory / Colab notebooks (finetune_asr_colab.ipynb, etc.)
├── tests/                          # Unified pytest suite (rl/, sim/, vision/, voice/, nlu/, tts/)
├── run_simulation.py               # Cross-platform launcher for backend servers + Godot
├── run_dashboard.py                # Gradio RL dashboard launcher (:7860)
├── pyproject.toml                  # Package metadata
├── pytest.ini                      # Unified pytest discovery across tests/
└── requirements.txt                # Dependency proxy (-r requirements/dev.txt)
```

---

## 3. Setup & Models

For full one-shot onboarding from Hugging Face (`ManhQuangAI/Robot-tics`), see [`SETUP_FROM_HF.md`](SETUP_FROM_HF.md). For general environment setup and configuration notes, see [`SETUP.md`](SETUP.md).

### Python Environments (Python 3.11–3.12, not 3.13)

```powershell
# Windows (PowerShell) — main simulation/RL/vision environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r sim_vision/python/requirements.txt
```

```bash
# Linux / macOS — dual venv layout expected by sim_vision launchers
python3.12 -m venv sim_vision/python/.venv
sim_vision/python/.venv/bin/pip install -r sim_vision/python/requirements.txt

# Isolated TTS venv (avoids dependency conflicts with vieneu==3.8.3)
python3.12 -m venv sim_vision/python/.venv-tts
sim_vision/python/.venv-tts/bin/pip install "vieneu==3.8.3" websockets
```

### Required Offline Models & Assets

All runtime models execute **100% offline** (downloaded via `hf download` per [`SETUP_FROM_HF.md`](SETUP_FROM_HF.md) or helper scripts in [`scripts/`](scripts)):

| Subsystem | Expected Local Path | Notes |
| :--- | :--- | :--- |
| **YOLO26 Detectors (`v6`/`M2`/`T2b`)** | `models/vision_three_detectors/{real_T2b/T2b.pt,tradeoff_M2/M2.pt,sim_v6/sim_v6.pt}` and `models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt` | `detector.py` prioritizes `T2b.pt → M2.pt → v6`; `M2`/`T2b` trained on `bushle v4` (academic, non-commercial use only). See [`EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`](docs/experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md) & [`01_VISION_AND_IDENTITY.md`](docs/reports/domains/01_VISION_AND_IDENTITY.md) |
| **Patient Identity** | `models/identity/` | `YuNet` + `OSNet x0.25` (`SFace` eval-only; download via `python -m identity.download_models`) |
| **STT (Vietnamese)** | `models/finetuned/phoasr_small_hospital_best/` | Falls back to `models/PhoASR-whisper-small/` (`python scripts/setup/download_phoasr.py`) |
| **NLU (Intent + Slot)** | `models/PhoBERT-base-v2-hospital-nlu/` + `models/VnCoreNLP/` | Used with `--nlu phobert` (requires JDK ≥ 8 & `JAVA_HOME`); `--nlu rule` is default |
| **TTS (Vietnamese)** | `models/Vie-neu-v3-turbo/onnx_update/` + `models/MOSS-Audio-Tokenizer-Nano-ONNX/` | Download via [`scripts/setup/download_tts.py`](scripts/setup/download_tts.py) |
| **RL Engage V3 (59-D)** | `experiments/checkpoints/PPOHospital-EngageV3_best.pt` | Round 12 Godot-trained `59-D -> 4-D` checkpoint (`--controller rl --policy v3`) |
| **NPC Voice Clips** | `data/processed/manifest.csv` + `data/processed/wav/` | 1,669 clips synced to Godot via `python -m voice.sync_voices` |

---

## 4. Running the Simulation, Dashboard & RL Training

### One-Command Simulation Launch (Recommended)

```bash
# Engage V3 RL (59-D) + PhoBERT NLU + auto-detected TTS + Godot 4.7.2:
python run_simulation.py --controller rl --policy v3 --nlu phobert

# Platform wrappers:
./run.sh --controller rl --policy v3 --nlu phobert
.\run.ps1 --controller rl --policy v3 --nlu phobert
run.bat --controller rl --policy v3 --nlu phobert

# Useful flags:
#   --yolo-model t2b|m2|v6   # Detector preset (default: auto T2b.pt -> M2.pt -> v6)
#   --nlu rule | phobert     # Rule-based NLU (default) vs fine-tuned PhoBERT
#   --policy v2 | v3         # Pure-Vision V2 (21-D) vs Engage V3 (59-D)
#   --with-tts / --no-tts    # Force or disable VieNeu-TTS server (:8767)
#   --no-godot               # Launch backend WebSocket servers only
#   --godot <path>           # Explicit Godot 4.7.2 executable path (or set GODOT_BIN)
```

### Interactive RL Telemetry Dashboard (`:7860`)

```bash
python run_dashboard.py
```

### Manual Component Launch (Separate Terminals)

First-time Godot asset import (use your local Godot `4.7.2` console executable via `$env:GODOT_BIN` on Windows or `GODOT_BIN` on Linux/macOS):

```powershell
# Initialize Godot project (first clone only)
& $env:GODOT_BIN --headless --editor --quit --path sim_vision/godot

# Terminal 1: YOLO26 + YuNet/OSNet ReID server (:8765)
# (omit --model to auto-resolve T2b.pt -> M2.pt -> v6; flag below explicitly loads sim-only v6)
python sim_vision/python/yolo_server.py --model models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt

# Terminal 2: STT + NLU server (:8766)
cd sim_vision/python; python -m voice.stt_server --nlu phobert

# Terminal 3: TTS server (:8767, optional)
cd sim_vision/python; python -m tts.tts_server

# Terminal 4: RL Policy server (:8768)
python sim_vision/python/rl_policy_server.py --checkpoint experiments/checkpoints/PPOHospital-EngageV3_best.pt

# Terminal 5: Godot simulation
& $env:GODOT_BIN --path sim_vision/godot
```

### Direct Godot RL Training (`:8770`)

```bash
python -m src.training.train_godot_v3 --envs 3 --eval-envs 1 --shift-s 480 --hours 6
```

---

## 5. Speech-to-Text (ASR) & NLU Pipeline

```bash
# 1. Convert audio samples to standardized 16 kHz mono PCM WAV into data/processed/wav/
python scripts/asr/convert_audio.py

# 2. Test single audio transcription from data/processed/wav/
python scripts/asr/test_asr.py data/processed/wav/<clip_name>.wav

# 3. Run full 70-sample ASR benchmark suite (WER, CER, RTF)
python scripts/asr/evaluate_asr.py
```

Benchmark outputs are indexed in [`experiments/results/README.md`](experiments/results/README.md) (including [`asr_summary.json`](experiments/results/asr_summary.json), `baseline_phoasr_small_test/`, and `ft_best_test/`).

---

## 6. Testing & Verification

### Python Test Suite (`pytest`)

[`pytest.ini`](pytest.ini) discovers all Python tests under [`tests/`](tests) (`rl/`, `sim/`, `vision/`, `voice/`, `nlu/`, `tts/`):

```bash
pytest -q
```

### Godot Test Suite (GUT Headless)

```powershell
& $env:GODOT_BIN --headless --path sim_vision/godot -s addons/gut/gut_cmdln.gd -gconfig=res://.gutconfig.json -gexit
```

---

## 7. Governance & Documentation

- **Agent Lifecycle:** `AUDIT → PLAN → IMPLEMENT → VERIFY → COMMIT → MERGE` ([`agents/rules/AGENT_AI.md`](agents/rules/AGENT_AI.md)).
- **Agent Onboarding & Handoff:** [`docs/shared/HOW_TO_SETUP_AI_AGENT.md`](docs/shared/HOW_TO_SETUP_AI_AGENT.md), [`docs/shared/HANDOFF_TEMPLATE.md`](docs/shared/HANDOFF_TEMPLATE.md).
- **Codebase Audit:** [`docs/shared/AUDIT_FULL_CODEBASE.md`](docs/shared/AUDIT_FULL_CODEBASE.md).
- **Decision Logs:** [`docs/AI-Human-logs/Vuong.md`](docs/AI-Human-logs/Vuong.md), [`docs/AI-Human-logs/Manh.md`](docs/AI-Human-logs/Manh.md), [`docs/AI-Human-logs/Tuan.md`](docs/AI-Human-logs/Tuan.md), [`docs/AI-Human-logs/Uyen.md`](docs/AI-Human-logs/Uyen.md).
