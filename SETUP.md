# SETUP.md — Environment & Project Setup for Robo-helper-in-Hospital

- **Motivation/Background**: New contributors and AI agents need a consistent, reproducible setup procedure for Python 3.11–3.12 virtual environments, Godot 4.7.2, JDK/VnCoreNLP, offline model weights, and governance checks without stale template boilerplate.
- **Purpose**: Provide clear, single-source environment setup, dependency installation, configuration, and verification instructions for **Robo-helper-in-Hospital**, cross-linking the Hugging Face full-bundle guide and main architecture manual.
- **Overview Pipeline**: Install system prerequisites (Python 3.11–3.12, Godot 4.7.2, JDK ≥ 8) → configure Python virtual environments → download offline weights & sync NPC voices → verify pytest & GUT suites.
- **Detailed Plan**: §1 Prerequisites & Cross-Links; §2 Repository Structure & Configuration; §3 Python Environment Setup; §4 Models & Assets; §5 Agent Governance Wiring; §6 Verification Checklist.
- **References**: [`README.md`](README.md), [`SETUP_FROM_HF.md`](SETUP_FROM_HF.md), [`docs/shared/HOW_TO_SETUP_AI_AGENT.md`](docs/shared/HOW_TO_SETUP_AI_AGENT.md), [`agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md`](agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md), [`configs/config.yaml.example`](configs/config.yaml.example), [`pyproject.toml`](pyproject.toml), [`requirements.txt`](requirements.txt).
- **Created**: 2026-07-25T00:00:00+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Prerequisites & Quick Links](#1-prerequisites--quick-links)
- [2. Repository Structure & Configuration](#2-repository-structure--configuration)
- [3. Python Environment Setup](#3-python-environment-setup)
- [4. Models, Voices & Godot Import](#4-models-voices--godot-import)
- [5. AI Agent Governance Workflow](#5-ai-agent-governance-workflow)
- [6. Verification Checklist](#6-verification-checklist)

---

## 1. Prerequisites & Quick Links

- **Python**: `3.11` or `3.12` (do **not** use `3.13`, which breaks `vieneu` / ONNX / PyTorch wheels).
- **Godot**: **`4.7.2` (standard edition, non-.NET)**. Expose `godot` on `PATH` or set `GODOT_BIN` (e.g., `$env:GODOT_BIN` on Windows).
- **Java (JDK)**: ≥ `8` (recommended: OpenJDK `17`) with `JAVA_HOME` set, required if running `--nlu phobert` with `VnCoreNLP`.
- **Git** & optional **ffmpeg** (needed only when re-processing raw audio clips).

> [!TIP]
> **Looking for the fastest fresh-machine setup?**
> Follow [`SETUP_FROM_HF.md`](SETUP_FROM_HF.md) to download the complete pre-packaged offline bundle (YOLO26n, Engage V3 `59-D` RL, YuNet/OSNet, PhoASR, PhoBERT-base-v2-hospital-nlu, VieNeu-TTS, and 1,669 NPC voice clips) from Hugging Face in one step, and consult [`README.md`](README.md) for architecture and runtime commands.

---

## 2. Repository Structure & Configuration

| File / Directory | Role & Action |
| :--- | :--- |
| [`README.md`](README.md) | Architecture diagram, localhost port map (`8765`–`8770`, `7860`), launch & test commands |
| [`SETUP_FROM_HF.md`](SETUP_FROM_HF.md) | Step-by-step fresh machine onboarding from Hugging Face (`ManhQuangAI/Robot-tics`) |
| [`agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md`](agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md) | Folder archetype specification and placement rules |
| [`docs/PURPOSE.md`](docs/PURPOSE.md) | Project objectives, quantitative targets, and scope boundaries |
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | Living 4-track roadmap (Vision, Voice/NLU/TTS, RL Engage V3, Digital Twin NPCs) |
| [`configs/config.yaml.example`](configs/config.yaml.example) | Configuration skeleton — copy to `configs/config.yaml` only if overriding generic script defaults |
| [`pyproject.toml`](pyproject.toml) | Package discovery & project metadata |
| [`pytest.ini`](pytest.ini) | Unified pytest configuration covering [`tests/`](tests) and [`sim_vision/python/tests/`](sim_vision/python/tests) |
| [`requirements.txt`](requirements.txt) | Root dev/training dependency proxy (`-r requirements/dev.txt`) |
| [`sim_vision/python/requirements.txt`](sim_vision/python/requirements.txt) | Pinned simulation server dependencies (YOLO, STT, NLU, RL) |
| [`agents/rules/RESULTS_REPORTING.md`](agents/rules/RESULTS_REPORTING.md) | Mandatory 5W1H metric reporting standard |

---

## 3. Python Environment Setup

Create the virtual environment(s) and install dependencies:

### Windows (PowerShell — Root `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Optional: Install CUDA PyTorch wheels first if using an NVIDIA GPU (match your driver CUDA version)
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
pip install -r sim_vision/python/requirements.txt
pip install -e .
```

### Linux / macOS (`sim_vision/python/.venv` + Isolated `.venv-tts`)

`run_simulation.py` automatically detects `.venv` at the repository root or `sim_vision/python/.venv`, and prefers `sim_vision/python/.venv-tts` for `vieneu==3.8.3` to isolate TTS dependencies:

```bash
python3.12 -m venv sim_vision/python/.venv
sim_vision/python/.venv/bin/pip install -U pip
sim_vision/python/.venv/bin/pip install -r sim_vision/python/requirements.txt
sim_vision/python/.venv/bin/pip install scipy huggingface_hub

python3.12 -m venv sim_vision/python/.venv-tts
sim_vision/python/.venv-tts/bin/pip install -U pip
sim_vision/python/.venv-tts/bin/pip install "vieneu==3.8.3" websockets
```

Verify the Python installation:

```bash
pytest -q
python -c "import src; print('Package discovery verified!')"
```

---

## 4. Models, Voices & Godot Import

1. **Download weights & NPC voice clips:** Follow [`SETUP_FROM_HF.md`](SETUP_FROM_HF.md#4-tải-model--giọng-npc-từ-hugging-face) (recommended) or use individual download scripts ([`scripts/setup/download_phoasr.py`](scripts/setup/download_phoasr.py), [`scripts/setup/download_tts.py`](scripts/setup/download_tts.py), `python -m identity.download_models` inside `sim_vision/python/`).
2. **Sync NPC voices to Godot:**
   ```bash
   cd sim_vision/python
   python -m voice.sync_voices
   cd ../..
   ```
3. **One-time Godot 4.7.2 asset import:**
   ```bash
   # Linux / macOS:
   "${GODOT_BIN:-godot}" --headless --path sim_vision/godot --import
   ```
   ```powershell
   # Windows (PowerShell):
   & $env:GODOT_BIN --headless --path sim_vision/godot --import
   ```
4. **Launch full simulation:** See [`README.md`](README.md#4-running-the-simulation-dashboard--rl-training) or run:
   ```bash
   python run_simulation.py --controller rl --policy v3 --nlu phobert
   ```

---

## 5. AI Agent Governance Workflow

Follow [`docs/shared/HOW_TO_SETUP_AI_AGENT.md`](docs/shared/HOW_TO_SETUP_AI_AGENT.md):
1. Immutable constitutional rules under [`agents/rules/`](agents/rules) are always-on.
2. Evolving research notes, roadmaps, experiment logs, and bug post-mortems live in [`docs/`](docs).
3. All engineering changes follow the 6-stage lifecycle in [`agents/rules/AGENT_AI.md`](agents/rules/AGENT_AI.md): `AUDIT → PLAN → IMPLEMENT → VERIFY → COMMIT → MERGE`.

---

## 6. Verification Checklist

- [ ] `pytest -q` passes across [`tests/`](tests) and [`sim_vision/python/tests/`](sim_vision/python/tests).
- [ ] `python -m pip check` reports no broken requirements.
- [ ] `python -c "import src"` succeeds via editable packaging (`pip install -e .`).
- [ ] Godot `4.7.2` headless GUT suite runs cleanly via `$env:GODOT_BIN` / `GODOT_BIN`.
- [ ] Required weights (`YOLO26n`, `PPOHospital-EngageV3_best.pt`, `models/identity/`, `phoasr_small_hospital_best`, `PhoBERT-base-v2-hospital-nlu`, `Vie-neu-v3-turbo`) are present locally (not committed to Git).
- [ ] Optional: [`configs/config.yaml.example`](configs/config.yaml.example) copied to `configs/config.yaml` only if running YAML-configured workflows.
