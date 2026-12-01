# Project Structure Audit

**Branch:** `integration/adaptive-voice` (base `quang-manh` @ `483037a` + Phase 2 adoptions)
**Date:** 2026-XX-XX
**Scope:** Full inventory of the Robo-helper-in-Hospital monorepo — Python backend services, Godot frontend, datasets, models, and their dependency graph — as input to the Adaptive Voice Architecture gap analysis.

---

## A. Repository Overview

The repo is a Vietnamese-language hospital robot simulation: a Godot 4 scene (`sim_vision/godot/`) talks over WebSockets to a set of Python backend servers (`sim_vision/python/`) that provide vision (YOLO), speech recognition (PhoASR/Whisper), NLU (PhoBERT intent + rule fallback), and speech synthesis (VieNeu / OmniVoice / hybrid TTS). A second, mostly independent codebase under `src/` implements an RL hospital-escort experiment stack (Gymnasium env, PPO agent, training/benchmark scripts, dashboard). Data assets live in `data/` (raw corpora, processed manifests, NLU seeds) and model checkpoints in `models/` + `models_finetuned/`.

### Top-level layout

| Path | Role |
|---|---|
| `run_simulation.py` / `run.sh` | Unified launcher: spawns YOLO, STT/NLU, optional TTS servers, then Godot; manages child-process lifecycle. |
| `sim_vision/python/` | Backend services + shared protocol. |
| `sim_vision/godot/` | Godot 4 project: scenes, scripts, addons (GUT). |
| `sim_vision/reports/` | Runtime-generated reports/logs output dir. |
| `src/` | RL training stack + data/NLU utilities (largely independent of the sim pipeline). |
| `scripts/` | Data-prep, download, eval, and audio-conversion scripts. |
| `data/` | `raw/` (gitignored corpora), `processed/` (manifests, wav, voice_cloning), `nlu/` (seed.csv, stats.md). |
| `models/` | Downloaded checkpoints: `yolov8n/`, `PhoASR-whisper-small/`, `PhoBert-base-v2/`, `Vie-neu-v3-turbo/` (incl. `gguf/voices/` bank), `MOSS-Audio-Tokenizer-*`. |
| `models_finetuned/` | `phobert-intent/` fine-tuned classifier. |
| `configs/` | `config.yaml.example` (pipeline skeleton), `voice_scripts.json`. |
| `requirements/` | `base.txt`, `dev.txt`. |
| `reports/ariadne/` | Phase audit/delivery reports (this file's home). |
| `docs/` | ~530KB of markdown notes adopted from `feat/fine-tuning`. |

### Entry points (must stay compatible — see gap analysis §4)

- `./run.sh` → `run_simulation.py` — the only user-facing entry point.
- Individual servers (CLI-runnable): `yolo_server.py`, `voice/stt_server.py`, `tts/tts_server.py`, `tts/hybrid_tts_server.py`, `rl_policy_server.py`.
- Godot project: `sim_vision/godot/project.godot` → `main.tscn`.
- RL training: `src/training/rl_hospital_train.py` and friends (separate stack).

---

## B. Backend Architecture (Python)

### B.1 Services and ports

| Server | File | Port | Purpose |
|---|---|---|---|
| Vision | `sim_vision/python/yolo_server.py` | `ws://127.0.0.1:8765` | Receives JPEG frames, returns person detections. |
| STT/NLU | `voice/stt_server.py` | `:8766` | Audio in → transcript → intent/slots/dialogue decision out. |
| TTS | `tts/tts_server.py` | `:8767` | Text → Vietnamese speech (VieNeu gguf). |
| Hybrid TTS | `tts/hybrid_tts_server.py` | `:8768` (env `HYBRID_TTS_WS_PORT`) | VieNeu + OmniVoice routed synthesis. |
| RL policy | `rl_policy_server.py` | `:8768` | PPO escort policy inference. |

**Port collision (documented defect):** `rl_policy_server.py` hardcodes `RL_WS_PORT = 8768`, and `tts/config.py` defaults `HYBRID_TTS_WS_PORT` to `8768`. They cannot run simultaneously on defaults; the hybrid server is env-overridable, the RL one needs `--port`. Flagged for Phase 7.

### B.2 AI modules

**`sim_vision/python/voice/`** — speech input + dialogue assets:

| Module | Responsibility |
|---|---|
| `config.py` | STT host/port/model paths (`STT_MODEL_ID` env-overridable). |
| `stt_server.py` | WebSocket server; transcribes → `nlu` pipeline → response payload. |
| `transcriber.py` | PhoASR/Whisper inference wrapper. |
| `text_norm.py`, `transcripts.py` | Vietnamese text normalization, transcript bookkeeping. |
| `intent.py` | Legacy/parallel intent helpers (overlaps `nlu/` — see gap analysis). |
| `responses.py`, `escort_lines.py` | Canned response + escort dialogue line banks. |
| `send_utterance.py`, `sync_voices.py`, `add_dataset_voices.py` | Tooling: utterance injection, voice-asset sync, dataset voice harvesting. |
| `audio_sim.py`, `eval_stt.py`, `analyze_dialogue.py`, `analyze_e2e.py`, `prepare_data.py` | Eval/analysis utilities. |

**`sim_vision/python/nlu/`** — the Understanding layer (already substantially built):

| Module | Responsibility |
|---|---|
| `nlu.py` | Orchestrates: rule-based intents + PhoBERT fallback. |
| `phobert_intent.py` | Inference on `models_finetuned/phobert-intent/`. |
| `dialogue.py` | Dialogue engine w/ clarify/repeat policy. |
| `policy.py`, `slots.py` | `decide(...)` response selection; slot extraction. |
| `segment.py`, `asr_noise.py`, `vi_numbers.py` | Utterance segmentation, ASR-noise augmentation, number normalization. |
| `train_phobert.py`, `build_dataset.py`, `eval_nlu.py` | Training/eval. |

**`sim_vision/python/tts/`** — the Output layer (already partially adaptive):

| Module | Responsibility |
|---|---|
| `config.py` | Ports, `MODEL_VERSION` / `OMNIVOICE_MODEL_VERSION`, `REPORTS_DIR`. |
| `tts_engine.py`, `omnivoice_engine.py` | VieNeu and OmniVoice backend wrappers. |
| `tts_router.py` | Routes synthesis to engine (hybrid path). |
| `tts_server.py`, `hybrid_tts_server.py` | WS frontends. |
| `speaker_registry.py` | **Already exists** — voice metadata registry (Phase 4 builds on this). |
| `pick_voice.py` | Speaker-selection logic. |
| `pregen.py`, `static_audio/`, `text_for_tts.py` | Pre-generated line caching. |
| `eval_tts_roundtrip.py` | Round-trip eval. |

**`sim_vision/python/` top-level:**

| Module | Responsibility |
|---|---|
| `protocol.py` | Shared WS constants (`WS_HOST/WS_PORT` = 8765) + `parse_frame`/`build_detections`/`build_error`. |
| `detector.py` | `YoloDetector` — person-only (`classes=[0]`), now with `resolve_model_path()` release-dir fallback (adopted Phase 2). |
| `yolo_server.py` | WS server over `YoloDetector`. |
| `rl_policy_server.py` | PPO policy WS server (port collision noted). |
| `send_image.py`, `analyze_logs.py` | Test/log tooling. |
| `gen_hospital_ambience.py` | Procedural ambience generator (numpy/soundfile/scipy) — adopted Phase 2. |

**`src/` — RL stack (parallel, not in the voice path):**

- `src/models/ppo_agent.py`
- `src/training/`: `hospital_env.py`, `rl_hospital_train.py`, `train_3floor_escort_2000ep.py`, `train_solo_patient.py`, `test_3floor_escort.py`, `benchmark_and_plot.py`
- `src/ui/rl_dashboard.py`; `src/utils/` (`checkpoint_utils.py`, `run_logger.py`); `src/data/stt/finetuning/scripts/` (`review_tool.py`, `validate_dataset.py`); `src/eval/`; `src/experiments/` (mostly empty skeletons).

### B.3 Model loading

- `detector.resolve_model_path()`: searches `models/<name>/`, release dirs, cwd-relative — adopted from `feat/audit-rl-engagement` (verified on all 3 path cases). Local setup ships only `models/yolov8n/yolov8n.pt`; no `release_models/` dir.
- STT: `voice/config.py::STT_MODEL_ID` (env override) → `models/PhoASR-whisper-small/`.
- NLU: `models/PhoBert-base-v2/` base + `models_finetuned/phobert-intent/`.
- TTS: `models/Vie-neu-v3-turbo/` (onnx + gguf + `gguf/voices/` 26-entry speaker bank incl. `manifest.json`); OmniVoice `g-group-ai-lab/g-omnivoice` (remote/pp1 versioned).
- TTS runs in a **separate venv** `.venv-tts` (`find_tts_python` in `run_simulation.py`) — dependency isolation for `vieneu`.

### B.4 Runtime dependencies

`requirements/base.txt` + `requirements/dev.txt`; separate `.venv-tts` for TTS. Notable deps exercised: `websockets`, `ultralytics`/YOLO, `transformers`/torch (PhoBERT, Whisper), `onnxruntime`, `llama-cpp`-family for gguf (vieneu), `numpy`/`soundfile`/`scipy` (ambience + audio eval), Gymnasium/PPO stack under `src/`.

---

## C. Godot Architecture

Project root: `sim_vision/godot/` (`project.godot` → `main.tscn`).

### C.1 Scenes

- **Core:** `main.tscn`, `robot.tscn`, `human.tscn`, `room.tscn`, `room_floor2.tscn`, `room_floor3.tscn` — **3-floor hospital** (verified against `hospital_map.json`: floor-4 rooms on that map are unreachable defects).
- **UI:** `subtitle.tscn`, `view_overlay.tscn`, `inspection_panel.tscn`.
- **Props:** ~27 scenes under `scenes/props/` (hospital furniture/fixtures).
- **Tooling:** `batch_run`, `detect_gate`, `dialogue_batch` tool scenes; GUT addon for unit tests.

### C.2 Scripts (`sim_vision/godot/scripts/`)

| Script | Responsibility |
|---|---|
| `main.gd` | Scene orchestration; `is_dialogue_state`; frame pump → yolo_server; detection → `_last_seen_ms` / controller. |
| `controller.gd` | Robot navigation; `pick_target` = highest-conf detection box. |
| `rl_controller*.gd` | RL-driven control path (talks to `rl_policy_server` :8768). |
| `dialogue_manager.gd` | LISTEN-guard, multi-NPC arbitration, `show_subtitle` — **interaction fixes adopted Phase 2** from `feat/pure-visual-rl`. |
| `hospital_npc.gd`, `npc.gd`, `human.gd` | NPC behaviour; `hospital_npc.gd` blocked-detection escort fix adopted Phase 2. |
| `stt_client.gd`, `tts_client.gd` | WS clients → :8766 / :8767(-8768). |
| `robot_voice.gd` | Robot speech playback (verified identical to fine-tuning branch — no adoption needed). |
| `dialogue_logger.gd` | Dialogue logging. |
| `config.gd`, `elevator_station.gd`, `inspection_panel.gd`, `subtitle.gd` | Config, elevator logic, panels/subtitles. |

### C.3 Audio & backend comms

- Mic/STT path: `stt_client.gd` → `voice/stt_server.py` (:8766) → NLU → response.
- Speech out: `tts_client.gd` → `tts_server.py`/`hybrid_tts_server.py` (:8767/:8768) → `robot_voice.gd` playback + `subtitle.gd`.
- Vision: `main.gd` → `yolo_server.py` (:8765) via `protocol.py` frame/detections schema.
- **Class-filtering gap:** `main.gd` treats *any* non-empty `dets` as "person seen" — hence audit branch's 17-class detector was **not** adopted (would make robot track wheelchairs/kiosks); person-only detector retained.

---

## D. Dataset Architecture

| Path | Contents |
|---|---|
| `data/raw/` (gitignored) | `real_voice/` (Lê Hà corpus root — Nam/Nữ 20/30/50 + Open_Datasets, ~104K files), `archives/`, `_backup_f30_reimport_2026-10-30`. |
| `data/processed/` | `manifest.csv`, `wav/`, `voice_cloning/`. |
| `data/processed/voice_cloning/` | Speakers: `Female 30`, `Male 30`, `Hoàng Tuấn`, `Lê Hà`, `Phương Uyên`; + `manifests/`, `profiles/`, `reports/`, `test/` (incl. generated `Nữ 10` test artifacts). |
| `data/nlu/` | `seed.csv`, `stats.md` — intent training data for `nlu/`. |
| `configs/voice_scripts.json` | Voice-line script definitions. |

Notes: `feat/data` (1,178-file curated subset) is a strict subset of local `real_voice/` — adopted for its `src/data/stt/` processing code, not raw audio. Voice-cloning eval pipeline scripts live in `scripts/voice_cloning/` (`eval_pipeline.py`, `run_pipeline.py`, `worker_asr.py`, `worker_emb.py`, `worker_gen.py`).

---

## E. Model Architecture

| Model | Path | Consumer |
|---|---|---|
| YOLOv8n (person-only) | `models/yolov8n/yolov8n.pt` | `detector.py` / `yolo_server.py` |
| PhoASR whisper-small | `models/PhoASR-whisper-small/` | `voice/transcriber.py` / `stt_server.py` |
| PhoBERT-base-v2 | `models/PhoBert-base-v2/` | `nlu/phobert_intent.py`, `nlu/train_phobert.py` |
| PhoBERT intent (fine-tuned) | `models_finetuned/phobert-intent/` | `nlu/phobert_intent.py` |
| VieNeu v3-turbo | `models/Vie-neu-v3-turbo/` (onnx_update, onnx_int8, gguf) | `tts/tts_engine.py`, `hybrid_tts_server.py` |
| VieNeu speaker bank | `models/Vie-neu-v3-turbo/gguf/voices/` (26 speakers + manifest.json) | `tts/speaker_registry.py`, `pick_voice.py` — **Phase 4 foundation** |
| MOSS Audio Tokenizer | `models/MOSS-Audio-Tokenizer-Nano{,-ONNX}/` | OmniVoice/zero-shot path |
| OmniVoice | `g-group-ai-lab/g-omnivoice` (versioned pp1) | `tts/omnivoice_engine.py` |
| PPO checkpoints | `src/utils/checkpoint_utils.py` managed | `rl_policy_server.py` |

Config compatibility: `configs/config.yaml.example` is a pipeline skeleton (dataset/dataloader/split/training) — not yet wired into the sim servers, which read `*/config.py` + env vars.

---

## F. Dependency Mapping

### F.1 Runtime dependency diagram

```mermaid
flowchart LR
    subgraph Godot["sim_vision/godot (frontend)"]
        M[main.gd]
        C[controller.gd]
        DM[dialogue_manager.gd]
        SC[stt_client.gd]
        TC[tts_client.gd]
        RV[robot_voice.gd / subtitle.gd]
        RLC[rl_controller.gd]
        NPC[hospital_npc.gd / npc.gd]
        M --> C
        M --> DM
        DM --> NPC
        DM --> SC
        DM --> TC
        TC --> RV
        M --> RLC
    end

    subgraph Backend["sim_vision/python (backend)"]
        YS[yolo_server.py :8765]
        DET[detector.py<br/>resolve_model_path]
        STS[voice/stt_server.py :8766]
        TR[voice/transcriber.py]
        NLU[nlu/nlu.py]
        PHI[nlu/phobert_intent.py]
        DLG[nlu/dialogue.py]
        POL[nlu/policy.py + slots.py]
        TS[tts/tts_server.py :8767]
        HTS[tts/hybrid_tts_server.py :8768]
        RT[tts/tts_router.py]
        VE[tts_engine.py → VieNeu]
        OE[omnivoice_engine.py]
        SR[speaker_registry.py + pick_voice.py]
        RLS[rl_policy_server.py :8768]
        RESP[voice/responses.py + escort_lines.py]
    end

    subgraph Models["models/"]
        Y8[yolov8n.pt]
        ASR[PhoASR-whisper-small]
        PB[PhoBert-base-v2 +<br/>models_finetuned/phobert-intent]
        VN[Vie-neu-v3-turbo<br/>+ gguf/voices bank]
        OV[g-omnivoice]
    end

    subgraph Data["data/ + configs/"]
        SEED[data/nlu/seed.csv]
        VC[data/processed/voice_cloning/]
        VS[configs/voice_scripts.json]
    end

    M -- "frames ws:8765" --> YS --> DET --> Y8
    SC -- "audio ws:8766" --> STS --> TR --> ASR
    STS --> NLU --> PHI --> PB
    NLU --> DLG --> POL --> RESP
    SEED -.->|trains| PHI
    TC -- "text ws:8767/8768" --> TS
    TC --> HTS --> RT
    RT --> VE --> VN
    RT --> OE --> OV
    TS --> SR --> VN
    VS -.->|line bank| RESP
    VC -.->|speaker data| SR
    RLC -- "obs ws:8768" --> RLS

    subgraph RL["src/ (parallel RL stack)"]
        ENV[training/hospital_env.py]
        PPO[models/ppo_agent.py]
        ENV --> PPO
    end
    PPO -.->|checkpoint| RLS
```

### F.2 Key couplings

- **`protocol.py`** is the vision schema shared by `yolo_server.py` ↔ `main.gd` — field changes are cross-language breaking.
- **`policy.decide(...)`** signature verified compatible between local and adopted branch versions — NLU internals may evolve behind it.
- **Dialogue contract:** Godot ↔ STT server payload (transcript + intent + response text) must stay stable; `dialogue_manager.gd` depends on `Main.is_dialogue_state`, `subtitle`, `active_npc` — all present locally.
- **RL bridge:** `rl_controller.gd` ↔ `rl_policy_server` (:8768) is additive, not on the voice path — but collides with hybrid TTS's default port.
- **Voice assets:** `escort_lines.py` + `escort_lines.json` (adopted) feed `responses.py`; `sync_voices.py`/`add_dataset_voices.py` manage `data/processed/voice_cloning/` ↔ speaker bank sync.

### F.3 Hardcoded / env-configured values (inventory)

- Ports: `protocol.WS_PORT=8765`, `voice/config.STT_WS_PORT=8766`, `tts/config.TTS_WS_PORT=8767`, `HYBRID_TTS_WS_PORT=8768` (env-overridable), `rl_policy_server.RL_WS_PORT=8768` (hardcoded, collides).
- Model paths: centralized in each `*/config.py`; `detector.resolve_model_path()` now tolerant of release-layout. `STT_MODEL_ID`, `HYBRID_TTS_WS_PORT` env-overridable — **inconsistent**: YOLO/NLU/RL lack equivalent env overrides.
- `configs/config.yaml` never materialized — sim servers do not read it.

---

## Appendix: Phase 2 adoptions reflected in this audit

- `detector.py` + `yolo_server.py`: `resolve_model_path()` (from `feat/audit-rl-engagement`).
- `dialogue_manager.gd`, `hospital_npc.gd`: interaction/escort fixes (from `feat/pure-visual-rl`).
- `voice/escort_lines.py` + `escort_lines.json`, `gen_hospital_ambience.py`, `hospital_map.json` floor fix, `sync_voices.py`, `stt_server.py` updates, `add_dataset_voices.py`, docs payload (from `feat/fine-tuning` / `feat/human-walk-animation` as applicable).
- Deferred (RL-coupled): `main.gd` RL changes, audit 17-class detector + ReID, `escort_monitor.gd`/`robot_announcer.gd`, audit `yolo_server.py`/`protocol.py` extensions.
