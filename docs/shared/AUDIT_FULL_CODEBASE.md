# Codebase Audit Report — Robo-helper-in-Hospital (antigravity)

- **Motivation/Background**: Full-repository consistency and health audit triggered after EXP-01 generalization work to surface drift between documentation, model weights, RL/Godot simulation, dependencies, and test assertions prior to fixes or branch merges.
- **Purpose**: Establish an authoritative, evidence-backed baseline and post-remediation status of documentation drift, architecture consistency, security, dependencies, test coverage, performance, and rulebase compliance on branch `antigravity` (audited at `73abe02`, synced and verified at `9e44f5e`).
- **Overview Pipeline**: Read-only static inspection across docs, vision/voice servers, RL/Godot simulation, dependencies, and governance rules, followed by parallel root-cause remediation (`Analyze cause → Rank hypotheses → Identify → Minimal fix`), fast-forward merge to `9e44f5e`, and live full `pytest` verification (`426` collected tests).
- **Detailed Plan**: §1 Executive Summary (with Drift Gate Summary); §2 Findings Summary; §3 Code Quality & Documentation Drift; §4 Security Vulnerabilities; §5 Dependency Health; §6 Architecture Consistency; §7 Test Coverage; §8 Performance Bottlenecks; §9 Compliance with Policies and Procedures; §10 Detailed Risk Analysis; §11 Overall Project Health; §12 Prioritized Action Plan.
- **References**: [CODEBASE_AUDIT.md](../../agents/rules/CODEBASE_AUDIT.md), [CODEBASE_AUDIT_TEMPLATE.md](../../agents/templates/CODEBASE_AUDIT_TEMPLATE.md), [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md), [FOLDER_STRUCTURE.md](../../agents/rules/FOLDER_STRUCTURE.md), [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md), [PYTORCH_FRAMEWORK_RULES.md](../../agents/rules/PYTORCH_FRAMEWORK_RULES.md), [COMMIT_CONVENTION.md](../../agents/rules/COMMIT_CONVENTION.md).
- **Created**: 2026-12-10T17:40:00+07:00
- **Last Updated**: 2026-12-10T18:20:00+07:00

---

[STATUS: ACTIVE]

> **AI-era audit perspective (read first):** In an Agent-AI-driven codebase, strict lint / style / naming conformance is a **low-priority** signal — most code is read and maintained by AI, which tolerates stylistic variance. Focus findings on what actually matters: **correctness, reproducibility, security, and runtime behavior**. Lint-only items (whitespace, import order, line length, unused-import nits) are informational at most and must never block a release.

---

## Table of Contents

- [1. Executive Summary](#1-executive-summary)
- [2. Findings Summary](#2-findings-summary)
- [3. Code Quality](#3-code-quality)
- [4. Security Vulnerabilities](#4-security-vulnerabilities)
- [5. Dependency Health](#5-dependency-health)
- [6. Architecture Consistency](#6-architecture-consistency)
- [7. Test Coverage](#7-test-coverage)
- [8. Performance Bottlenecks](#8-performance-bottlenecks)
- [9. Compliance with Policies and Procedures](#9-compliance-with-policies-and-procedures)
- [10. Detailed Risk Analysis](#10-detailed-risk-analysis)
- [11. Overall Project Health](#11-overall-project-health)
- [12. Prioritized Action Plan](#12-prioritized-action-plan)

---

## 1. Executive Summary

> **Scope:** Audited branch `antigravity` (`73abe02`), merged `origin/antigravity` (`9e44f5e`), and applied minimal root-cause fixes across all 20 findings on 2026-12-10 (`425 passed, 1 skipped` out of `426` collected tests; uncommitted in working tree pending user review/commit).

### Codebase Drift Audit Summary

- **Branch / Revision:** `antigravity (HEAD: 9e44f5e + uncommitted remediation pass)`
- **Working Tree:** `Uncommitted remediation edits + user's Patient_09 room.tscn/npc_ha.tscn; all 15 .import CRLF diffs cleared via .gitattributes`
- **Findings:**
  - ✅ FOLDER_STRUCTURE alignment: `/agents` isolation clean (`presentation_slidecraft_0.html` relocated, `desktop.ini` removed, `test_smoke.py` hardened), `logs/.gitkeep` & `data/raw/.gitkeep` added, `scratch/` & runtime logs ignored.
  - ✅ Package imports & launchers: 0 syntax errors, `run_simulation.py` / `run.bat` / `run.ps1` / `pyproject.toml` / `train_godot_v3.py` hardened (`sys.path.insert` hacks documented as P1.5 tech debt).
  - ✅ Claimed artifacts, tests & docs: Core runtime docs synced (`YOLO26n` 17-class, `59-D` Engage V3, `PhoASR` + `PhoBERT v2`), `rl_controller.gd` doors synced, unsafe `torch.load` fixed, and live `pytest` passes **`425 passed, 1 skipped` (`426` total, `0` failures)**.
- **Verdict:** `CLEAN - PROCEED` *(for runtime correctness, security, tests & primary docs; optional P2/historical archival items tracked as `PARTIALLY RESOLVED`)*

**What is strong:**
- The active runtime stack works end-to-end with verified weights on disk: 17-class `YOLO26n` + YuNet/OSNet ReID (`yolo_server.py`), fine-tuned `phoasr_small_hospital_best` + `PhoBERT-base-v2-hospital-nlu` (`stt_server.py`), VieNeu-TTS v3 ONNX (`tts_server.py`), and `59-D` Engage V3 PPO (`rl_policy_server.py`).
- Inter-service networking is cleanly partitioned across `127.0.0.1` ports (`8765`, `8766`, `8767`, `8768`, `8770`, `8781+`, `7860`) with zero port collisions or `0.0.0.0` exposures.
- All `426` collected `pytest` cases now pass cleanly (`425 passed, 1 skipped, 0 failed`), including fixed Floor 2/3 door checks, dashboard discovery, doctor avoidance reward check, and checkpoint roundtrip verification.

**Remaining low-risk follow-ups:**
- User's uncommitted scene addition ([room.tscn](../../sim_vision/godot/scenes/room.tscn) referencing `sim_vision/godot/scenes/props/npc_ha.tscn`, `Patient_09`) requires explicit user review before committing/re-exporting `hospital_layout.json` (`AUD-9`).
- Previously committed teammate scan/MP4 assets (~89 MB in `docs/AI-Human-logs/` and `npc_*_scan/`) remain tracked to avoid deleting collaborator checkouts without explicit approval (`AUD-16`), while future MP4s/scans/run logs are ignored.
- Legacy `src/training/*.py` script consolidation (`AUD-13`) and historical doc/notebook header backfills (`AUD-20`) remain scheduled polish items.

Overall rating: **Good** ([§11](#11-overall-project-health)); remaining follow-ups in [§12](#12-prioritized-action-plan).

---

## 2. Findings Summary

> ### Finding Resolution Status Vocabulary
> - **`RESOLVED`**: The specific defect/risk has been completely remediated, validated by automated tests or physical inspection, and verified on disk.
> - **`PARTIALLY RESOLVED`**: An interim mitigation, partial patch, or workaround has been applied, but remaining work or pending verification is required for complete resolution.
> - **`NOT RESOLVED`**: The finding has been diagnosed and documented, but no corrective engineering action has yet been taken.

| ID | Area | Severity | Status | Title | Section |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `AUD-1` | Architecture | **High** | `RESOLVED` | Vision model drift: docs, `project.godot`, and docstrings updated from `YOLOv8`/`YOLOv6` to active 17-class `YOLO26n` | [6. Architecture Consistency](#6-architecture-consistency) |
| `AUD-2` | Architecture | **High** | `RESOLVED` | RL & sensor drift: `31-D` routing disambiguated (`act_dim`), `59-D` Engage V3 docstrings/docs synced, superseded docs tagged | [6. Architecture Consistency](#6-architecture-consistency) |
| `AUD-3` | Architecture | **High** | `RESOLVED` | Godot Floor 2 & 3 doorway coordinates synced in `rl_controller.gd` (`tests/test_nav_layout.py` `13/13` pass) | [6. Architecture Consistency](#6-architecture-consistency) |
| `AUD-4` | Test Coverage | **High** | `RESOLVED` | All 6 failing tests fixed (`425 passed, 1 skipped` / `426` total) and `test_rl_hospital.py` relocated to `sim_vision/python/tests/` | [7. Test Coverage](#7-test-coverage) |
| `AUD-5` | Architecture | **High** | `RESOLVED` | `rl_dashboard.py` + 8 legacy/eval scripts + `train_godot_v3.py --out` updated to resolve `experiments/train/runs/` cleanly | [6. Architecture Consistency](#6-architecture-consistency) |
| `AUD-6` | Security | **High** | `RESOLVED` | Unsafe `torch.load` calls in `identity/models.py:81`, `identity/osnet.py:485`, `run_inference_pure_vision.py:117` migrated to `weights_only=True` | [4. Security Vulnerabilities](#4-security-vulnerabilities) |
| `AUD-7` | Code Quality | **High** | `RESOLVED` | Template boilerplate replaced across `README.md`/`SETUP.md`/`PURPOSE.md`/`OVERVIEW.md`, broken links & snapshots fixed | [3. Code Quality](#3-code-quality) |
| `AUD-8` | Architecture | **Medium** | `RESOLVED` | `train_phobert.py` CUDA device priority fixed, `PhoASR` naming synced, `hospital_map.json` shared `315`/`302` rooms verified intentional | [6. Architecture Consistency](#6-architecture-consistency) |
| `AUD-9` | Architecture | **Medium** | `PARTIALLY RESOLVED` | `.gitattributes` cleared all 15 `.import`/CRLF diffs; `room.tscn` + `npc_ha.tscn` (`Patient_09`) preserved intact for user review | [6. Architecture Consistency](#6-architecture-consistency) |
| `AUD-10` | Code Quality | **Medium** | `RESOLVED` | `run_simulation.py` (`Any`, duplicate append, `21-D V2/59-D V3` help, TTS warning) and `train_godot_v3.py` (full seed, bounded restarts) fixed | [3. Code Quality](#3-code-quality) |
| `AUD-11` | Dependencies | **Medium** | `RESOLVED` | `pyproject.toml`, `requirements/base.txt`, `requirements.txt`, `sim_vision/python/requirements.txt`, `run.bat`, `run.ps1` reconciled | [5. Dependency Health](#5-dependency-health) |
| `AUD-12` | Dependencies | **Medium** | `RESOLVED` | Broken `sim_vision/python/.venv` removed & ignored, macOS `JAVA_HOME` guarded, `GODOT_BIN`/`GODOT` unified, personal paths removed | [5. Dependency Health](#5-dependency-health) |
| `AUD-13` | Code Quality | **Medium** | `PARTIALLY RESOLVED` | `experiments/runs/` paths fixed in legacy scripts & `pyproject.toml` named; script archiving and `sys.path.insert` removal deferred | [3. Code Quality](#3-code-quality) |
| `AUD-14` | Test Coverage | **Medium** | `PARTIALLY RESOLVED` | Added `test_checkpoint_utils.py`, `test_dashboard.py` & `31-D` disambiguation tests, relocated `test_rl_hospital.py`; live Godot E2E still manual | [7. Test Coverage](#7-test-coverage) |
| `AUD-15` | Performance | **Medium** | `RESOLVED` | `train_godot_v3.py` closes log FDs, bounds restarts (`--max-restarts`), and escalates `terminate()` to `wait(timeout=5.0)` + `kill()` | [8. Performance Bottlenecks](#8-performance-bottlenecks) |
| `AUD-16` | Performance | **Medium** | `PARTIALLY RESOLVED` | `.gitignore` expanded and runtime logs untracked (`git rm --cached`); collaborator scan assets/MP4s preserved to avoid breaking checkouts | [8. Performance Bottlenecks](#8-performance-bottlenecks) |
| `AUD-17` | Security | **Low** | `RESOLVED` | `rl_dashboard.py` warns on unauthenticated `--share` / `0.0.0.0` exposure (tested in `tests/test_dashboard.py`) | [4. Security Vulnerabilities](#4-security-vulnerabilities) |
| `AUD-18` | Performance | **Low** | `RESOLVED` | Dead 17-ray LiDAR raycasting gated off by default via `@export var enable_legacy_lidar: bool = false` in `robot.gd` / `main.gd` | [8. Performance Bottlenecks](#8-performance-bottlenecks) |
| `AUD-19` | Compliance | **Medium** | `RESOLVED` | `/agents` non-governance files removed/relocated, `test_smoke.py` hardened, `.gitkeep`s added, `scratch/` ignored | [9. Compliance with Policies and Procedures](#9-compliance-with-policies-and-procedures) |
| `AUD-20` | Compliance | **Low** | `PARTIALLY RESOLVED` | 17 active docs & `experiments/results/README.md` brought to `MD_CONVENTION.md` compliance; historical logs/commits/registry.json unchanged | [9. Compliance with Policies and Procedures](#9-compliance-with-policies-and-procedures) |

Cross-reference: severity totals and policy alignment → [§9](#9-compliance-with-policies-and-procedures) and [§10](#10-detailed-risk-analysis).

---

## 3. Code Quality

### `AUD-7`: Severe Documentation, Template Boilerplate & Broken-Link Drift
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** Top-level and planning documentation has diverged sharply from the implemented system, still retains unfilled template boilerplate, and contains broken cross-reference links:
  - **Unfilled template boilerplate:** [README.md](../../README.md) (lines 1, 3, 18–60, 75) is still titled `# Data-Science-Major-Project` and its architecture diagram cites non-existent template modules (`transforms.py`, `dataloader.py`, `build_model.py`, `train_model.py`, `evaluate_model.py`). [SETUP.md](../../SETUP.md) (lines 1–117) is an untouched `Deep_learning_template` guide referencing missing `configs/config.yaml`. [docs/PURPOSE.md](../PURPOSE.md) and [docs/OVERVIEW.md](../OVERVIEW.md) retain 100% unfilled `[...]` template placeholders.
  - **Broken relative links:** [README.md](../../README.md) (line 72), [SETUP.md](../../SETUP.md) (lines 7, 46), [docs/README.md](../README.md) (line 11), and [agents/rules/MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md) (line 7) link to missing `agents/rules/CREATE_FOLDER_STRUCTURE_TEMPLATE.md` (actual location: [agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md](../../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md)). [docs/README.md](../README.md) (line 31) points to missing `docs/shared/ML_PIPELINE_REFERENCE_v3.md` (actual: [docs/references/ML_PIPELINE_REFERENCE_v3.md](../references/ML_PIPELINE_REFERENCE_v3.md) and [v4](../references/ML_PIPELINE_REFERENCE_v4.md)). [docs/OVERVIEW.md](../OVERVIEW.md) uses `../../agents/templates/...` depth and links to 8 non-existent `docs/phases/01..04` and `docs/progress/01..04` files.
  - **Missing referenced paths & outdated snapshots:** [README.md](../../README.md) (lines 96, 263) and [docs/guide.md](../guide.md) (lines 101, 103) cite missing `data/raw/` and `data/processed/real_voice/sample_001.wav` (audio lives in `data/processed/wav/`). [docs/guide.md](../guide.md) (dated `2026-10-22`) claims only 70 clips exist vs `1,669` in [data/processed/manifest.csv](../../data/processed/manifest.csv), and omits RL escorting. [docs/UPGRADE_HRI_PLAN.md](../UPGRADE_HRI_PLAN.md) (line 40) cites missing `nlu/escort_lines.py` (actual: [sim_vision/godot/data/escort_lines.json](../../sim_vision/godot/data/escort_lines.json)). [docs/VISION_UPGRADE_PLAN.md](../VISION_UPGRADE_PLAN.md) cites `YOLO26s` in §1–§3 then abruptly asks about `YOLO11m vs. RT-DETR-L` at line 94, and cites missing `data/faces_vn/` at line 87. [docs/bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md](../bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md) (line 96) cites missing `scratch/diagnose_helped.py` and is omitted from [docs/bugs/README.md](../bugs/README.md).
  - **Conflicting test/runtime claims across docs:** Reported test counts vary across 5 docs (`44/81` in `README.md`, `279/142` in `docs/guide.md`, `164` GUT in `BUG_01`, `~280/177` in `SETUP_FROM_HF.md`, `202` GUT in `UPGRADE_HRI_PLAN.md`; live `pytest` collects `415`). PyTorch CUDA indexes conflict (`cu124` in `README.md:147`, `cu130` in `SETUP.md:74`, `cu121` in `requirements.txt:10`), and Godot target versions conflict (`4.3+`, `4.7`, `4.7.2`). [SETUP_FROM_HF.md](../../SETUP_FROM_HF.md) (lines 15, 25, 193) pins stale branch `feat/human-walk-animation` / `feat/rl-v3-engagement` and checks `obs_dim=21` in §8 verification.
- **Affected:** [README.md](../../README.md), [SETUP.md](../../SETUP.md), [SETUP_FROM_HF.md](../../SETUP_FROM_HF.md), [docs/README.md](../README.md), [docs/PURPOSE.md](../PURPOSE.md), [docs/OVERVIEW.md](../OVERVIEW.md), [docs/guide.md](../guide.md), [docs/VISION_UPGRADE_PLAN.md](../VISION_UPGRADE_PLAN.md), [docs/UPGRADE_HRI_PLAN.md](../UPGRADE_HRI_PLAN.md), [docs/bugs/README.md](../bugs/README.md), [docs/bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md](../bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md), [agents/rules/MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md).
- **Remediation:** Update [README.md](../../README.md), [SETUP_FROM_HF.md](../../SETUP_FROM_HF.md), [docs/README.md](../README.md), [docs/PURPOSE.md](../PURPOSE.md), [docs/OVERVIEW.md](../OVERVIEW.md), and fix broken links; mark superseded plans with `[STATUS: SUPERSEDED]` — tracked in [Action P0.5](#12-prioritized-action-plan).
- **Resolution Evidence:** All 17 doc files updated; automated validation confirmed `CHECKED_FILES: 17`, `BAD_HEADERS: []`, `BAD_PATHS: []`, `BAD_LINKS: []`, `STALE_HITS: []`. (`agents/rules/MD_CONVENTION.md:7` left untouched per `/agents` immutability rule.)

---

### `AUD-10`: Launcher & Trainer Reliability Bugs (`run_simulation.py`, `train_godot_v3.py`)
- **Severity:** Medium
- **Status:** `RESOLVED`
- **Description:**
  1. [run_simulation.py](../../run_simulation.py) uses `Any` in module annotations (lines 18, 25, 35) without importing `Any` from `typing` (currently masked only by `from __future__ import annotations` if evaluated lazily).
  2. [run_simulation.py](../../run_simulation.py) (lines 503–504) appends `godot_proc` to `CHILD_PROCESSES` twice on consecutive lines.
  3. [run_simulation.py](../../run_simulation.py) (line 246) `--rl-checkpoint` help text erroneously describes `PPOHospital-PureVisionV2_best.pt` as `pure vision 29-D` (actual V2 is `21-D`; `29-D` was V1), and lines 185/200/246 lag behind V3 (`59-D`) as active default.
  4. [run_simulation.py](../../run_simulation.py) (line 439) ignores the boolean return value of `wait_for_ws(8767, ...)` for TTS (continues silently even if TTS fails to bind).
  5. [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py) (line 109) seeds only `torch.manual_seed(args.seed)` (omitting `np.random`, `random`, and CUDA), and lines 369/420 respawn crashed Godot instances with the identical seed and no max-restart bound.
- **Affected:** [run_simulation.py](../../run_simulation.py#L18-L504), [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py#L109-L420).
- **Remediation:** Fix missing `Any` import, duplicate append, CLI help/defaults, full RNG seeding, and bounded crash respawn — tracked in [Action P1.3](#12-prioritized-action-plan).
- **Resolution Evidence:** Fixed `Any` import, duplicate `append`, `--rl-checkpoint` help (`21-D V2 / 59-D V3`), and TTS `8767` warning in [run_simulation.py](../../run_simulation.py) (`run_simulation.py --help` exited `0`); switched [train_godot_v3.py](../../src/training/train_godot_v3.py) to `seed_everything()` + `--max-restarts 8` with attempt-offset seeds.

---

### `AUD-13`: Large Legacy RL Script Surface & `sys.path.insert` Hacks
- **Severity:** Medium
- **Status:** `PARTIALLY RESOLVED`
- **Description:**
  - At least 10 superseded RL training/eval scripts remain mixed directly alongside active Engage V3 code in `src/training/` (`rl_hospital_train.py`, `train_solo_patient.py`, `train_3floor_escort_2000ep.py`, `test_3floor_escort.py`, `train_visual_rl.py`, `train_visual_rl_in_the_wild.py`, `train_pure_vision_rl.py`, `train_pure_vision_v2.py`, `hospital_env_vision.py`, `hospital_env_pure_vision.py`, `benchmark_and_plot.py`), creating ambiguity over active entrypoints and inflating dead code.
  - `13` Python files use `sys.path.insert` hacks to bypass package resolution for cross-directory bare imports (including `from rl_policy_server import PolicyRunner, load_agent` inside [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py#L41-L46) and `from nlu import ...` inside [scripts/rl/eval_godot_escort.py](../../scripts/rl/eval_godot_escort.py#L141-L143)).
- **Affected:** [src/training/eval_engage_v3.py](../../src/training/eval_engage_v3.py#L15), [src/training/train_engage_v3.py](../../src/training/train_engage_v3.py#L28), [src/training/train_engage_v3_skills.py](../../src/training/train_engage_v3_skills.py#L35), [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py#L41-L46), [src/training/legacy/train_pure_vision_rl.py](../../src/training/legacy/train_pure_vision_rl.py#L29), [src/training/train_pure_vision_v2.py](../../src/training/train_pure_vision_v2.py#L28), [scripts/rl/eval_godot_escort.py](../../scripts/rl/eval_godot_escort.py#L141-L143), [scripts/rl/eval_visual_checkpoint.py](../../scripts/rl/eval_visual_checkpoint.py#L25), [scripts/asr/gen_hospital_texts.py](../../scripts/asr/gen_hospital_texts.py#L30-L31), [scripts/asr/qc_synth_asr.py](../../scripts/asr/qc_synth_asr.py#L27-L28), [scripts/rl/run_inference_pure_vision.py](../../scripts/rl/run_inference_pure_vision.py#L47), [scripts/rl/visual_mock_train.py](../../scripts/rl/visual_mock_train.py#L38), [sim_vision/python/rl_policy_server.py](../../sim_vision/python/rl_policy_server.py#L28).
- **Remediation:** Archive superseded RL scripts into a clear legacy subfolder (or deprecate) and expose `sim_vision` / `src` cleanly via editable install in [pyproject.toml](../../pyproject.toml) — tracked in [Action P1.5](#12-prioritized-action-plan).
- **Resolution Evidence:** Fixed `experiments/runs/` paths across legacy scripts and properly named [pyproject.toml](../../pyproject.toml); moving legacy files and removing `sys.path.insert` retained for a separate refactor so existing CLI invocations stay unbroken.

---

## 4. Security Vulnerabilities

### `AUD-6`: Unsafe `torch.load` Without `weights_only=True`
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** While 17 `torch.load` calls in `src/` and [rl_policy_server.py](../../sim_vision/python/rl_policy_server.py#L532) enforce `weights_only=True`, **3 runtime/inference scripts** deserialize checkpoints using pickle without restriction (allowing arbitrary code execution on untrusted `.pt`/`.pth` artifacts), violating [PYTORCH_FRAMEWORK_RULES.md §3.1](../../agents/rules/PYTORCH_FRAMEWORK_RULES.md):
  1. `sim_vision/python/identity/models.py:81` — passes explicit `weights_only=False` when loading OSNet weights.
  2. `sim_vision/python/identity/osnet.py:485` — calls `torch.load(cached_file)` with neither `weights_only=True` nor `map_location`.
  3. `scripts/rl/run_inference_pure_vision.py:117` — passes explicit `weights_only=False` on checkpoint dicts.
  *(Note: [src/utils/checkpoint_utils.py](../../src/utils/checkpoint_utils.py#L84-L86) uses `pickle.loads` on RNG state inside saved training checkpoints.)*
- **Affected:** [sim_vision/python/identity/models.py](../../sim_vision/python/identity/models.py#L81), [sim_vision/python/identity/osnet.py](../../sim_vision/python/identity/osnet.py#L485), [scripts/rl/run_inference_pure_vision.py](../../scripts/rl/run_inference_pure_vision.py#L117).
- **Remediation:** Migrate all 3 calls to `weights_only=True` (using `map_location="cpu"` and loading only tensor `state_dict` keys where needed) — tracked in [Action P0.3](#12-prioritized-action-plan).
- **Resolution Evidence:** All 3 calls updated to `weights_only=True`; verified with `ReidModel(device='cpu').embed(...)` (`(1, 512) float32`) and `PPOHospital-PureVision_best.pt` smoke tests (exit `0`).

---

### `AUD-17`: Unauthenticated Local WebSocket & Gradio Endpoints
- **Severity:** Low
- **Status:** `RESOLVED`
- **Description:** None of the WebSocket servers (`8765`, `8766`, `8767`, `8768`, `8770`) or [src/ui/rl_dashboard.py](../../src/ui/rl_dashboard.py#L728-L735) (`7860`) implement token authentication or WebSocket `Origin` validation. Risk is low during normal local operation because all servers bind strictly to `127.0.0.1` (zero `0.0.0.0` bindings found), and no `shell=True`, `os.system`, `eval(`, `exec(`, or hardcoded secrets exist in inspected modules. Risk rises only if [run_dashboard.py](../../run_dashboard.py) is launched with `--share` or `--host 0.0.0.0`.
- **Affected:** [sim_vision/python/yolo_server.py](../../sim_vision/python/yolo_server.py#L94-L107), [sim_vision/python/voice/stt_server.py](../../sim_vision/python/voice/stt_server.py#L272-L289), [sim_vision/python/tts/tts_server.py](../../sim_vision/python/tts/tts_server.py#L149-L164), [sim_vision/python/rl_policy_server.py](../../sim_vision/python/rl_policy_server.py#L77-L78), [src/ui/rl_dashboard.py](../../src/ui/rl_dashboard.py#L728-L735).
- **Remediation:** Add an optional auth warning when `--share`/`0.0.0.0` is passed to Gradio and document localhost-only trust boundaries — tracked in [Action P2.4](#12-prioritized-action-plan).
- **Resolution Evidence:** Added `warn_if_unauthenticated_exposure` in [rl_dashboard.py](../../src/ui/rl_dashboard.py) emitting a `UserWarning` on `share=True` or `host="0.0.0.0"` without auth; verified by `tests/test_dashboard.py::test_unauthenticated_exposure_warning`.

---

## 5. Dependency Health

### `AUD-11`: Divergent Requirement Files, Missing Runtime Dependencies & Dual Pytest Config
- **Severity:** Medium
- **Status:** `RESOLVED`
- **Description:**
  - **Placeholder `pyproject.toml`:** [pyproject.toml](../../pyproject.toml#L5-L10) keeps template `name = "project-name"` and declares zero `[project.dependencies]`.
  - **Split, contradictory requirements:** [requirements.txt](../../requirements.txt#L18) proxies [requirements/dev.txt](../../requirements/dev.txt#L1) → [requirements/base.txt](../../requirements/base.txt) using unpinned `>=` lower bounds (`numpy>=2.0.0`, `torch>=2.2.0`, `ultralytics>=8.3.0`), whereas [sim_vision/python/requirements.txt](../../sim_vision/python/requirements.txt#L2-L20) duplicates a separate exact-pinned set (`torch==2.14.1`, `transformers==5.20.2`, `numpy==2.5.4`, `ultralytics==8.4.183`) and mixes test packages (`pytest==9.1.1`, `pytest-asyncio==1.4.0`) into runtime requirements.
  - **Missing runtime packages actually imported:** At least `14` imported third-party packages are absent from both `requirements/base.txt` and `sim_vision/python/requirements.txt`, relying on transitive installs or manual setup: `scipy` (25 imports, e.g. [hospital_env.py](../../src/training/hospital_env.py#L21)), `gradio` ([rl_dashboard.py](../../src/ui/rl_dashboard.py#L24)), `vieneu` ([tts_engine.py](../../sim_vision/python/tts/tts_engine.py#L102), only mentioned in comment at `sim_vision/python/requirements.txt:21`), `underthesea` ([segment.py](../../sim_vision/python/nlu/segment.py#L39)), `huggingface_hub` ([tts_engine.py](../../sim_vision/python/tts/tts_engine.py#L97)), `soxr` ([eval_tts_roundtrip.py](../../sim_vision/python/tts/eval_tts_roundtrip.py#L30)), `gdown` ([osnet.py](../../sim_vision/python/identity/osnet.py#L451)), `scikit-image` ([reconstruct_gaps.py](../../sim_vision/python/identity/scan/reconstruct_gaps.py#L22)), `face_alignment` ([make_npc_faces_3d.py](../../sim_vision/python/identity/make_npc_faces_3d.py#L237)), `torchaudio` ([gen_synth_tts.py](../../scripts/asr/gen_synth_tts.py#L29)), `pyarrow` ([select_bud500_refs.py](../../scripts/asr/select_bud500_refs.py#L28)), `google-genai` ([rename_session2_images.py](../../scripts/vision/rename_session2_images.py#L20)), `omnivoice` ([gen_synth_tts.py](../../scripts/asr/gen_synth_tts.py#L30)), and `pxr` ([usdz_to_obj.py](../../sim_vision/python/identity/scan/usdz_to_obj.py#L11)). Additionally, `py_vncorenlp`, `rapidfuzz`, and `statsmodels` appear in `sim_vision/python/requirements.txt` only; `pyyaml`, `optuna`, `tabulate`, `pillow`, `tensorboard`, `torchvision`, `accelerate`, and `av` appear in `requirements/base.txt` only.
  - **Dual pytest configuration:** [pyproject.toml](../../pyproject.toml#L16-L23) defines `testpaths = ["tests"]` without `asyncio_mode`, while [pytest.ini](../../pytest.ini#L1-L9) overrides it with `testpaths = tests sim_vision/python/tests`, `pythonpath = . sim_vision/python`, and `asyncio_mode = auto`.
  - **Venv launcher mismatch:** [run.bat](../../run.bat#L5) and [run.ps1](../../run.ps1#L8) assume only root `.venv`, unlike [run.sh](../../run.sh#L10-L13) and [run_simulation.py](../../run_simulation.py#L83-L88) which also inspect `sim_vision/python/.venv`.
- **Affected:** [pyproject.toml](../../pyproject.toml), [pytest.ini](../../pytest.ini), [requirements.txt](../../requirements.txt), [requirements/base.txt](../../requirements/base.txt), [sim_vision/python/requirements.txt](../../sim_vision/python/requirements.txt), [run.bat](../../run.bat), [run.ps1](../../run.ps1).
- **Remediation:** Unify dependency tiers under `requirements/` + `[project.optional-dependencies]` in `pyproject.toml`, remove duplicate `pytest` block from `pyproject.toml`, and clarify single vs dual venv behavior across launchers — tracked in [Action P1.1](#12-prioritized-action-plan).
- **Resolution Evidence:** Populated [pyproject.toml](../../pyproject.toml) (`name = "robo-helper-in-hospital"`, 18 core deps + extras), removed duplicate `[tool.pytest.ini_options]`, reconciled `requirements/base.txt`, `requirements.txt` (`cu124`), and `sim_vision/python/requirements.txt`, and updated `run.bat`/`run.ps1` directory-safe venv resolution (verified via `tomllib`, PowerShell AST parse, and `pytest`).

---

### `AUD-12`: Broken macOS `.venv` Symlink, Hardcoded User Paths & `GODOT`/`GODOT_BIN` Mismatch
- **Severity:** Medium
- **Status:** `RESOLVED`
- **Description:**
  - `sim_vision/python/.venv` is checked into the workspace as a 75-byte broken macOS symlink pointing to `/Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/python/.venv`. On Windows, it acts as a regular file rather than a directory.
  - [sim_vision/python/nlu/config.py](../../sim_vision/python/nlu/config.py#L32) hardcodes `DEFAULT_JAVA_HOME = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"`, breaking `NLU_SEGMENTER=vncorenlp` on Windows/Linux unless `JAVA_HOME` is explicitly exported.
  - Multiple docs and scripts hardcode author-specific machine paths: [README.md](../../README.md#L232) (`C:\Users\TDV\Downloads\Godot4\...`), [train_godot_v3.py](../../src/training/train_godot_v3.py#L332-L335) (`C:\Program Files\Godot_v4.7.2-stable_win64.exe\...` and `/opt/homebrew/bin/godot`), [docs/RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md) (`11` `file:///C:/document/...` URIs), [benchmark_and_plot.py](../../src/training/legacy/benchmark_and_plot.py#L173-L176), [EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md](../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md#L257), and [rename_session2_images.py](../../scripts/vision/rename_session2_images.py#L21-L31) (`/content/drive/...`).
  - **Environment variable inconsistency:** [run_simulation.py](../../run_simulation.py#L114) and [SETUP_FROM_HF.md](../../SETUP_FROM_HF.md#L55) read `GODOT_BIN`, whereas [EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md](../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md#L257) documents `$env:GODOT` (and `train_godot_v3.py` uses `--godot` CLI / hardcoded fallback).
- **Affected:** `sim_vision/python/.venv`, [sim_vision/python/nlu/config.py](../../sim_vision/python/nlu/config.py#L32), [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py#L332-L335), [run_simulation.py](../../run_simulation.py#L114), [README.md](../../README.md#L232), [docs/RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md), [src/training/legacy/benchmark_and_plot.py](../../src/training/legacy/benchmark_and_plot.py#L173-L176).
- **Remediation:** Remove broken `sim_vision/python/.venv` artifact, replace personal `file:///C:/...` links with relative paths, support both `GODOT_BIN` and `GODOT` cleanly in Python launchers/trainers, and guard OS-specific `JAVA_HOME` defaults — tracked in [Action P1.2](#12-prioritized-action-plan).
- **Resolution Evidence:** Removed and gitignored `sim_vision/python/.venv`; guarded `DEFAULT_JAVA_HOME` behind `sys.platform == "darwin"`; unified `GODOT_BIN` & `GODOT` in `run_simulation.py` and `train_godot_v3.py`; replaced all personal `file:///C:/...` & `C:\Users\TDV\...` links in docs and `benchmark_and_plot.py` with relative paths.

---

## 6. Architecture Consistency

### Verified Runtime Port Map (`Info`)
- **Severity:** Info (Positive verification)
- **Status:** `RESOLVED` (Verified clean)
- **Description:** All active servers bind `127.0.0.1` cleanly with zero port collisions:
  - `8765`: YOLO + ReID WS ([protocol.py](../../sim_vision/python/protocol.py#L17-L18), [yolo_server.py](../../sim_vision/python/yolo_server.py#L94-L107))
  - `8766`: STT + NLU WS ([voice/config.py](../../sim_vision/python/voice/config.py#L15-L16), [stt_server.py](../../sim_vision/python/voice/stt_server.py#L272-L289))
  - `8767`: TTS WS ([tts/config.py](../../sim_vision/python/tts/config.py#L17-L18), [tts_server.py](../../sim_vision/python/tts/tts_server.py#L149-L164))
  - `8768`: RL Policy WS ([rl_policy_server.py](../../sim_vision/python/rl_policy_server.py#L77-L78), [rl_policy_client.gd](../../sim_vision/godot/scripts/rl_policy_client.gd#L15))
  - `8770`: Godot Multi-Env RL Trainer WS ([train_godot_v3.py](../../src/training/train_godot_v3.py#L411-L443))
  - `8781+`: Per-Env YOLO WS instances during Godot training ([train_godot_v3.py](../../src/training/train_godot_v3.py#L52))
  - `7860`: RL Gradio Dashboard ([rl_dashboard.py](../../src/ui/rl_dashboard.py#L728-L735))

---

### `AUD-1`: Vision Model Drift (`YOLOv8` / `YOLOv6` Claims vs Active 17-Class `YOLO26n`)
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** Actual live vision loads **`models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt`** (`17` hospital classes from [classes_17.json](../../sim_vision/python/classes_17.json), `5.45 MB`), verified at [detector.py](../../sim_vision/python/detector.py#L43) and [run_simulation.py](../../run_simulation.py#L358-L365), plus **YuNet** (`face_detection_yunet_2023mar.onnx`) and **OSNet x0.25** (`osnet_x0_25_msmt17.pth`) via `ReidAugmenter` ([reid_service.py](../../sim_vision/python/identity/reid_service.py#L61-L63)), while **SFace** is eval-only ([identity/models.py](../../sim_vision/python/identity/models.py#L5-L23)). Numerous docs, Godot metadata, and Python docstrings still contradict this ground truth:

| Location | Claimed in Doc / Code | Actual Runtime Ground Truth |
| :--- | :--- | :--- |
| [README.md](../../README.md#L152-L178) | Primary vision is `YOLOv8n` COCO (`models/yolov8n/yolov8n.pt`); omits `YOLO26n` 17-class, YuNet, OSNet | Loads `yolo26n_hospital_robot_best_map92.6.pt` (17 classes) + YuNet + OSNet x0.25 |
| [docs/guide.md](../guide.md#L11) | `yolov8n/yolov8n.pt` (1-class person), omits `YOLO26n` and `models/identity/` | Same 17-class `YOLO26n` + YuNet + OSNet stack |
| [docs/RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md#L56) | `YOLOv8` single person bounding box | Same 17-class `YOLO26n` |
| [sim_vision/godot/project.godot](../../sim_vision/godot/project.godot#L14) | `config/description="Robot tìm người bằng YOLOv8n trong Godot."` | Uses `YOLO26n` 17-class via `yolo_server.py` |
| [detector.py](../../sim_vision/python/detector.py#L1), [yolo_server.py](../../sim_vision/python/yolo_server.py#L3-L100) | Docstrings say `--model yolov8n.pt` and `YOLOv6 / YOLOv8` | Model is `YOLO26n` (`v6_best` training iteration); `yolo26n.pt` fallback path doesn't exist |
| [camera_vision_model.py](../../src/training/camera_vision_model.py#L4-L116), [hospital_env.py](../../src/training/hospital_env.py#L1051), [hospital_env_vision.py](../../src/training/hospital_env_vision.py#L6), [train_visual_rl.py](../../src/training/legacy/train_visual_rl.py#L4-L273), [train_visual_rl_in_the_wild.py](../../src/training/legacy/train_visual_rl_in_the_wild.py#L7) | Comments/docstrings cite `YOLOv8` bounding-box detections | Emulates pinhole detections matching `YOLO26n` |
| [EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md](../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md#L59) | Lists `YuNet/SFace/OSNet ReID` as active live models | `SFace` is experimental/eval-only per `identity/models.py:5,22` |

- **Affected:** [README.md](../../README.md#L152-L178), [docs/guide.md](../guide.md#L11-L93), [docs/RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md#L56), [EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md](../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md#L59), [sim_vision/godot/project.godot](../../sim_vision/godot/project.godot#L14), [sim_vision/python/detector.py](../../sim_vision/python/detector.py#L1-L43), [sim_vision/python/yolo_server.py](../../sim_vision/python/yolo_server.py#L3-L100), [src/training/camera_vision_model.py](../../src/training/camera_vision_model.py#L4-L116).
- **Remediation:** Update docstrings, `project.godot`, and markdown docs to consistently reflect `YOLO26n` (17 classes) + YuNet + OSNet x0.25 — tracked in [Action P0.5](#12-prioritized-action-plan).
- **Resolution Evidence:** Updated docstrings (`detector.py`, `yolo_server.py`, `camera_vision_model.py`, `hospital_env.py`, `hospital_env_vision.py`, `train_visual_rl*.py`), `project.godot:14`, `README.md`, `SETUP_FROM_HF.md`, `EXP_01`, and `VISION_UPGRADE_PLAN.md` to reference active 17-class `YOLO26n` + YuNet + OSNet x0.25 (`SFace` eval-only).

---

### `AUD-2`: RL Observation/Sensor Drift (`59-D` vs `31-D`/`29-D`/`21-D`, `obs_dim=31` Collision & Dead LiDAR)
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** Active RL is **Engage V3 (`59-D` obs, `4-D` action `[v, omega, head_pitch, ask]`)** built atop V2's **5-sector front-camera depth** (`15` rays, `86.4°` HFOV, `4.0 m`, zero LiDAR), with checkpoints `PPOHospital-EngageV3_round11c_59d.pt` (2D sim) and `PPOHospital-EngageV3_best.pt` (Godot fine-tuned). However, code, defaults, and docs show major drift:
  - **Code `obs_dim=31` routing collision (`rl_policy_server.py`):** [sim_vision/python/rl_policy_server.py](../../sim_vision/python/rl_policy_server.py#L68) includes `31` in `V3_DIMS = (31, 32, OBS_DIM_V3_R8, OBS_DIM_V3_R9, OBS_DIM_V3)`. Because line 174 routes `(29, OBS_DIM_V2, *V3_DIMS)` to Pure Vision/V3, the Legacy 31-D LiDAR handler at line 329 is unreachable for 31-D checkpoints.
  - **Stale server default:** [sim_vision/python/rl_policy_server.py](../../sim_vision/python/rl_policy_server.py#L79) still sets `DEFAULT_CHECKPOINT = "experiments/checkpoints/PPOHospital-PureVisionV2_best.pt"` (21-D V2) instead of active V3 (`PPOHospital-EngageV3_best.pt`).
  - **Stale class/module docstrings:** [src/training/hospital_env_engage_v3.py](../../src/training/hospital_env_engage_v3.py#L12-L28) docstring header states `Observation (31-D) = V2 21-D +` and stops at slot `44`, omitting indices `[45..58]` added for `OBS_DIM_V3 = 59` (line 60). [src/models/ppo_agent.py](../../src/models/ppo_agent.py#L3-L39) documents only 31-D/37-D/29-D and defaults to `obs_dim=29, act_dim=2`.
  - **Dead/redundant LiDAR bridge code:** [sim_vision/godot/scripts/rl_env_bridge.gd](../../sim_vision/godot/scripts/rl_env_bridge.gd#L14) hardcodes `OBS_DIM = 31` LiDAR, and [rl_controller.gd](../../sim_vision/godot/scripts/rl_controller.gd#L112-L144) relies on 17-ray LiDAR fallback.
  - **Superseded design docs:** [docs/RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md) describes `17-ray 200° LiDAR`, `31-D obs`, `180 s` single-floor shifts, and `rl_hospital_train.py` with no `SUPERSEDED` tag. [docs/RL_V3_DESIGN.md](../RL_V3_DESIGN.md) top spec (lines 25–38) says `31-D` while later rounds append `45-D` and `59-D`. [docs/UPGRADE_HRI_PLAN.md](../UPGRADE_HRI_PLAN.md#L15-L16) claims RL obs stays fixed at `21-D` (contradicted by V3 `59-D` and disabled `EscortMonitor` auto-hold).
- **Affected:** [sim_vision/python/rl_policy_server.py](../../sim_vision/python/rl_policy_server.py#L68-L329), [src/training/hospital_env_engage_v3.py](../../src/training/hospital_env_engage_v3.py#L12-L68), [src/models/ppo_agent.py](../../src/models/ppo_agent.py#L3-L39), [sim_vision/godot/scripts/rl_env_bridge.gd](../../sim_vision/godot/scripts/rl_env_bridge.gd#L14-L214), [docs/RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md), [docs/RL_V3_DESIGN.md](../RL_V3_DESIGN.md), [docs/UPGRADE_HRI_PLAN.md](../UPGRADE_HRI_PLAN.md).
- **Remediation:** Disambiguate `obs_dim=31` (inspect model action dim `act_dim=4` vs `2` or explicit checkpoint metadata), update `ppo_agent.py`/`hospital_env_engage_v3.py`/`RL_V3_DESIGN.md` summaries, switch default policy/docs to V3 `59-D`, and mark `RL_TRAINING_PLAN.md` superseded — tracked in [Action P1.4](#12-prioritized-action-plan) and [Action P0.5](#12-prioritized-action-plan).
- **Resolution Evidence:** `PolicyRunner` in [rl_policy_server.py](../../sim_vision/python/rl_policy_server.py) disambiguates `obs_dim=31` via `act_dim` (tested in `tests/test_pure_vision_obs.py`); `ppo_agent.py`, `hospital_env_engage_v3.py`, `RL_V3_DESIGN.md`, `UPGRADE_HRI_PLAN.md`, `RL_TRAINING_PLAN.md`, `README.md`, and `SETUP_FROM_HF.md` updated/marked superseded.

---

### `AUD-3`: Godot Floor 2 & 3 Doorway Coordinate Drift in `rl_controller.gd`
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** `room_floor2.tscn` (lines 349–363, instanced at `X = +50`) and `hospital_layout.json` (`_derive_doors()` in [hospital_env.py](../../src/training/hospital_env.py#L333-L349)) agree on Floor 2 north `(42.0, 50.0, 58.0)` / south `(41.0, 50.0, 57.5)` and Floor 3 north `(92.0, 100.0, 108.0)` / south `(91.0, 100.0, 107.5)`. However, [sim_vision/godot/scripts/rl_controller.gd](../../sim_vision/godot/scripts/rl_controller.gd#L43-L46) hardcodes drifted coordinates despite claiming sync in line 39:
  - `"2_north"`: `[41.65, 50.0, 58.35]` (±0.35 m drift — actively fails `tests/test_nav_layout.py::test_godot_routing_doors_match_layout`)
  - `"2_south"`: `[41.925, 50.0, 57.5]` (+0.925 m drift on `Door_220`)
  - `"3_north"`: `[91.65, 100.0, 108.35]` (±0.35 m drift)
  - `"3_south"`: `[91.925, 100.0, 107.5]` (+0.925 m drift)
- **Affected:** [sim_vision/godot/scripts/rl_controller.gd](../../sim_vision/godot/scripts/rl_controller.gd#L39-L46), [tests/test_nav_layout.py](../../tests/test_nav_layout.py#L30-L38).
- **Remediation:** Sync `DOORS` in `rl_controller.gd` to `(42.0, 50.0, 58.0)`, `(41.0, 50.0, 57.5)`, `(92.0, 100.0, 108.0)`, `(91.0, 100.0, 107.5)` (or load directly from `hospital_layout.json`) and verify `test_nav_layout.py` passes — tracked in [Action P0.1](#12-prioritized-action-plan).
- **Resolution Evidence:** Synced `2_north`/`2_south`/`3_north`/`3_south` in [rl_controller.gd](../../sim_vision/godot/scripts/rl_controller.gd#L43-L46); `tests/test_nav_layout.py` passed `13/13`.

---

### `AUD-5`: `experiments/runs/` Relocation Broke Dashboard & 8 Evaluation/Training Scripts
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** Historical runs were moved from `experiments/runs/` into `experiments/train/runs/` (leaving `experiments/runs/` empty with only `.gitkeep`), while [src/ui/rl_dashboard.py](../../src/ui/rl_dashboard.py) and `8` training/eval/inference scripts still read/glob `experiments/runs/`:
  - Breaks all 3 run-discovery tests in [tests/test_dashboard.py](../../tests/test_dashboard.py#L14-L40) (`find_existing_runs()` returns `[]`).
  - Breaks checkpoint discovery / default resume paths in [test_3floor_escort.py](../../src/training/legacy/test_3floor_escort.py#L28), [train_3floor_escort_2000ep.py](../../src/training/legacy/train_3floor_escort_2000ep.py#L35), [train_solo_patient.py](../../src/training/legacy/train_solo_patient.py#L38), [train_visual_rl.py](../../src/training/legacy/train_visual_rl.py#L35), [train_visual_rl_in_the_wild.py](../../src/training/legacy/train_visual_rl_in_the_wild.py#L38), [scripts/rl/eval_visual_checkpoint.py](../../scripts/rl/eval_visual_checkpoint.py#L31-L33), [scripts/rl/run_inference_pure_vision.py](../../scripts/rl/run_inference_pure_vision.py#L56) (raises `FileNotFoundError`), and [scripts/rl/visual_mock_train.py](../../scripts/rl/visual_mock_train.py#L45). Additionally, [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py#L472) still defaults `--out` to `experiments` (`experiments/runs/`).
- **Affected:** [src/ui/rl_dashboard.py](../../src/ui/rl_dashboard.py), [tests/test_dashboard.py](../../tests/test_dashboard.py), plus the 8 `experiments/runs/` consumer scripts listed above.
- **Remediation:** Update `find_existing_runs()` and script path resolvers to scan `experiments/train/runs/`, `experiments/runs/`, and `experiments/generalization_test/**/runs/` recursively (or adjust `test_dashboard.py` fixtures so tests don't depend on gitignored run folders) — tracked in [Action P0.1](#12-prioritized-action-plan).
- **Resolution Evidence:** Updated [rl_dashboard.py](../../src/ui/rl_dashboard.py) (`RUNS_DIRS`), `test_dashboard.py` (`7/7` pass), all 8 eval/legacy scripts, and `train_godot_v3.py --out`.

---

### `AUD-8`: Voice, NLU & Mock Hospital Map Drift
- **Severity:** Medium
- **Status:** `RESOLVED`
- **Description:**
  - **NLU runtime default mismatch:** Both [run_simulation.py](../../run_simulation.py#L203) and [stt_server.py](../../sim_vision/python/voice/stt_server.py#L284) default to `--nlu rule`, even though fine-tuned `models/PhoBERT-base-v2-hospital-nlu/` (540 MB) is present and prioritized by `resolve_phobert_ft_dir()` ([nlu/config.py](../../sim_vision/python/nlu/config.py#L17-L28)). Meanwhile, [SETUP_FROM_HF.md](../../SETUP_FROM_HF.md#L32) still directs users to legacy `models_finetuned/phobert-intent/`.
  - **`train_phobert.py` omits CUDA:** `pick_device()` in [sim_vision/python/nlu/train_phobert.py](../../sim_vision/python/nlu/train_phobert.py#L54) only checks `mps` and `cpu`, falling back to CPU on Windows/Linux NVIDIA GPUs.
  - **Empty weight directories:** `models/PhoBert-base-v2/` and `models_finetuned/phobert-intent_v1_20261022/` contain tokenizer/config files without `.safetensors` or `.bin` weights, causing offline [train_phobert.py](../../sim_vision/python/nlu/train_phobert.py) to fail `missing_files()`.
  - **Mock `hospital_map.json` room collisions:** Marked `"is_mock": true` at [hospital_map.json](../../sim_vision/python/voice/hospital_map.json#L2); both `Cơ xương khớp` (`:38`) and `Sản` (`:57`) map to room `"315"`, while `Nhi` (`:47`) maps to `"302"` which `rooms` (`:172-173`) defines as `"Phòng siêu âm tim"`.
  - **Doc naming drift:** [EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md](../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md#L44) and [RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md#L122) call the ASR model `PhoWhisper STT` instead of `PhoASR-whisper-small` (`phoasr_small_hospital_best`).
- **Affected:** [run_simulation.py](../../run_simulation.py#L203), [sim_vision/python/voice/stt_server.py](../../sim_vision/python/voice/stt_server.py#L284), [sim_vision/python/nlu/train_phobert.py](../../sim_vision/python/nlu/train_phobert.py#L54), [sim_vision/python/voice/hospital_map.json](../../sim_vision/python/voice/hospital_map.json#L38-L173), `models/PhoBert-base-v2/`, [SETUP_FROM_HF.md](../../SETUP_FROM_HF.md#L32), [EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md](../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md#L44).
- **Remediation:** Add `torch.cuda.is_available()` to `train_phobert.py:pick_device()`, clarify `--nlu rule` vs `phobert` default in docs/launchers, deduplicate mock room numbers in `hospital_map.json`, and rename `PhoWhisper` references to `PhoASR` — tracked in [Action P1.4](#12-prioritized-action-plan).
- **Resolution Evidence:** Added `torch.cuda.is_available()` priority in [train_phobert.py](../../sim_vision/python/nlu/train_phobert.py); verified shared `315`/`302` rooms in [hospital_map.json](../../sim_vision/python/voice/hospital_map.json) intentionally match `hospital_layout.json` and `build_test_hospital.gd` (tests expect them); updated [SETUP_FROM_HF.md](../../SETUP_FROM_HF.md), [README.md](../../README.md), and [EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md](../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md) to `PhoASR-whisper-small` & `PhoBERT-base-v2-hospital-nlu`. All 157 vision/voice/NLU tests passed.

---

### `AUD-9`: Dirty Godot Working Tree & Scene / Layout Entity Drift
- **Severity:** Medium
- **Status:** `PARTIALLY RESOLVED`
- **Description:**
  - `git status --short` shows `18` dirty Godot files: `15` modified `.import` files under `patient_f14/` and `patient_m02/`, `project.godot` (LF/CRLF), modified [room.tscn](../../sim_vision/godot/scenes/room.tscn#L69), and untracked [npc_ha.tscn](../../sim_vision/godot/scenes/props/npc_ha.tscn).
  - Unstaged [room.tscn](../../sim_vision/godot/scenes/room.tscn#L1233-L1236) instances `res://scenes/props/npc_ha.tscn` (`Patient_09`), which will break scene loading on any fresh clone if committed without `npc_ha.tscn`.
  - [room.tscn](../../sim_vision/godot/scenes/room.tscn#L1223-L1236) includes `Patient_07`, `Patient_08`, and `Patient_09`, whereas [src/training/hospital_layout.json](../../src/training/hospital_layout.json) only exports `Patient_01..Patient_06`.
- **Affected:** [sim_vision/godot/scenes/room.tscn](../../sim_vision/godot/scenes/room.tscn#L69-L1236), `sim_vision/godot/scenes/props/npc_ha.tscn`, [src/training/hospital_layout.json](../../src/training/hospital_layout.json), [sim_vision/godot/project.godot](../../sim_vision/godot/project.godot).
- **Remediation:** Decide whether to discard or cleanly commit `npc_ha.tscn` + `room.tscn`, revert spurious `.import`/CRLF diffs, and re-export `hospital_layout.json` to match `room.tscn` NPCs — tracked in [Action P0.4](#12-prioritized-action-plan).
- **Resolution Evidence:** Added Godot LF rules (`*.import`, `*.godot`, `*.tscn`, `*.tres`, `*.gd`, `*.cfg`) to [.gitattributes](../../.gitattributes) and cleared all 15 `.import` / `project.godot` CRLF diffs. Verified [npc_ha.tscn](../../sim_vision/godot/scenes/props/npc_ha.tscn) (`Patient_09`) is structurally valid and referenced by [room.tscn](../../sim_vision/godot/scenes/room.tscn); both preserved intact for user commit decision (`hospital_layout.json` re-export left until scene changes are finalized).

---

## 7. Test Coverage

### `AUD-4`: 6 Failing Automated Tests in Live `pytest` + Orphaned Test File
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** Running `.\.venv\Scripts\python.exe -m pytest -q` against `HEAD: 73abe02` executed `415` tests (`408 passed, 6 failed, 1 skipped`):

| Test Case | Failure Message / Cause | Linked Defect |
| :--- | :--- | :--- |
| [test_dashboard.py::test_find_existing_runs_returns_runs](../../tests/test_dashboard.py#L14-L17) | `AssertionError: assert 0 > 0` (`find_existing_runs()` returns `[]` after runs moved to `experiments/train/runs/`) | [AUD-5](#aud-5-experimentsruns-relocation-broke-dashboard--8-evaluationtraining-scripts) |
| [test_dashboard.py::test_find_checkpoints_for_run](../../tests/test_dashboard.py#L25-L26) | `AssertionError: assert 0 > 0` (same cause) | [AUD-5](#aud-5-experimentsruns-relocation-broke-dashboard--8-evaluationtraining-scripts) |
| [test_dashboard.py::test_inspect_run_and_generate_plots](../../tests/test_dashboard.py#L35-L37) | `AssertionError: assert 0 > 0` (same cause) | [AUD-5](#aud-5-experimentsruns-relocation-broke-dashboard--8-evaluationtraining-scripts) |
| [test_nav_layout.py::test_godot_routing_doors_match_layout](../../tests/test_nav_layout.py#L27-L37) | `assert np.allclose([41.65, 50.0, 58.35], (42.0, 50.0, 58.0), atol=0.001)` (`rl_controller.gd` Floor 2/3 door drift) | [AUD-3](#aud-3-godot-floor-2--3-doorway-coordinate-drift-in-rl_controllergd) |
| [test_pure_vision_obs.py::test_doctor_channel_and_avoidance](../../tests/test_pure_vision_obs.py#L46-L65) | `AssertionError: Expected doctor avoidance penalty, got reward -0.8600000143051147` (threshold expects `< -2.0`, env reward changed) | Reward / test expectation drift |
| [test_smoke.py::test_core_directories_exist](../../tests/test_smoke.py#L20-L42) | `AssertionError: missing directory: data/raw` (directory absent on disk and gitignored without `.gitkeep`) | [AUD-7](#aud-7-severe-documentation-template-boilerplate--broken-link-drift) |

  - Additionally, `sim_vision/python/test_rl_hospital.py` previously sat directly in `sim_vision/python/` outside both `tests/` and `sim_vision/python/tests/`, so neither root [pytest.ini](../../pytest.ini#L2) nor `sim_vision/python/pytest.ini` collected it (now moved to [sim_vision/python/tests/test_rl_hospital.py](../../sim_vision/python/tests/test_rl_hospital.py)).
- **Affected:** [tests/test_dashboard.py](../../tests/test_dashboard.py), [tests/test_nav_layout.py](../../tests/test_nav_layout.py), [tests/test_pure_vision_obs.py](../../tests/test_pure_vision_obs.py#L46-L65), [tests/test_smoke.py](../../tests/test_smoke.py#L20-L42), [sim_vision/python/tests/test_rl_hospital.py](../../sim_vision/python/tests/test_rl_hospital.py).
- **Remediation:** Fix all 6 failing tests (`rl_controller.gd` doors, `rl_dashboard.py` run discovery / test fixture, `test_pure_vision_obs.py` doctor penalty alignment, `data/raw/.gitkeep` or smoke dir list) and move/remove orphaned `test_rl_hospital.py` — tracked in [Action P0.1](#12-prioritized-action-plan).
- **Resolution Evidence:** All 6 failures resolved (`rl_controller.gd`, `rl_dashboard.py`, `test_pure_vision_obs.py` aligned with D-068 `PENALTY_DOCTOR_PROXIMITY = -0.30` against doctor-free baseline, `data/raw/.gitkeep` added) and `test_rl_hospital.py` moved to [sim_vision/python/tests/test_rl_hospital.py](../../sim_vision/python/tests/test_rl_hospital.py). Full `.\.venv\Scripts\python.exe -m pytest -q` passed **`425 passed, 1 skipped` (`426` collected, `0` failures)** on `9e44f5e`.

---

### `AUD-14`: Major Subsystems With Zero Automated Tests
- **Severity:** Medium
- **Status:** `PARTIALLY RESOLVED`
- **Description:** Existing tests cover env logic, protocol encode/decode, mocked servers, and NLU/STT units well (`16` files / `111` tests in `tests/` + `17` files / `186` unit tests in `sim_vision/python/tests/`), leaving these critical paths completely untested:
  1. **RL training & resume loops:** `train_godot_v3.py`, `train_engage_v3.py`, `train_engage_v3_skills.py`, `eval_engage_v3.py`, `godot_reward.py`, `local_memory.py`, plus `src/utils/checkpoint_utils.py` and `src/utils/run_logger.py`.
  2. **Runtime launcher & Gradio UI callbacks:** `run_simulation.py`, `run_dashboard.py`, `src/ui/visual_env_renderer.py`, and Gradio event wiring in `rl_dashboard.py`.
  3. **3D Digital Twin / NPC scan pipeline:** `identity/models.py`, `identity/osnet.py`, `make_npc_faces*.py`, `eval_*.py`, and all 10 scripts in `sim_vision/python/identity/scan/`.
  4. **Real model weights & live Godot bridge:** `detector.py` real YOLO inference, `transcriber.py`, `phobert_intent.py` real inference, `tts_engine.py`, and GDScript scenes (no GUT run verified in Windows `.venv`).
- **Affected:** [src/utils/checkpoint_utils.py](../../src/utils/checkpoint_utils.py), [src/utils/run_logger.py](../../src/utils/run_logger.py), [run_simulation.py](../../run_simulation.py), [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py), [sim_vision/python/detector.py](../../sim_vision/python/detector.py), `sim_vision/python/identity/`.
- **Remediation:** Add lightweight smoke tests for `checkpoint_utils.py` roundtrip, `run_simulation.py --help` / config wiring, and `detector.py` class mapping — tracked in [Action P2.3](#12-prioritized-action-plan).
- **Resolution Evidence:** Added [tests/test_checkpoint_utils.py](../../tests/test_checkpoint_utils.py) (full-state + RNG roundtrip), `test_policy_server_31d_disambiguates_legacy_vs_v3`, multi-root & auth-warning tests in [tests/test_dashboard.py](../../tests/test_dashboard.py), and wired [sim_vision/python/tests/test_rl_hospital.py](../../sim_vision/python/tests/test_rl_hospital.py) into `pytest`; live Godot/3D-scan E2E remains offline/manual.

---

## 8. Performance Bottlenecks

### `AUD-15`: Multi-Env Godot Training VRAM Pressure & Process Lifecycle Leaks
- **Severity:** Medium
- **Status:** `RESOLVED`
- **Description:**
  - [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py#L354-L405) defaults (`--envs 3 --eval-envs 1`) spawn **4 separate `yolo_server.py` processes** (each loading PyTorch/YOLO + OSNet ReID) concurrently with **4 Godot 4.7 Forward+ 3D instances** and optional `run_simulation.py` voice models (PhoASR + PhoBERT + VieNeu). On single-GPU laptops, this risks VRAM contention, thermal throttling, and hitting the 240 s `wait_port` startup timeout (`:342`).
  - [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py#L365-L398) opens log files passed to `subprocess.Popen(stdout=...)` without closing parent file handles, and its `finally` block (`:427-429`) calls `p.terminate()` without `.wait(timeout=...)` / `.kill()`, risking lingering Godot/YOLO processes on Windows.
- **Affected:** [src/training/train_godot_v3.py](../../src/training/train_godot_v3.py#L342-L429).
- **Remediation:** Close parent log file descriptors right after `Popen`, add `wait(timeout=5)` + `kill()` escalation on cleanup, and document single-GPU `--envs` VRAM guidelines — tracked in [Action P1.3](#12-prioritized-action-plan).
- **Resolution Evidence:** Updated [train_godot_v3.py](../../src/training/train_godot_v3.py) to close parent `Popen` log handles immediately (`with open(...)`), close `tr.log_f` / `tr.metrics_f`, cap restarts (`--max-restarts 8`), and escalate `terminate()` to `.wait(timeout=5.0)` + `.kill()` in `finally`.

---

### `AUD-16`: Git Repository Bloat, Ignored-Yet-Tracked Binaries & Duplicate Weights
- **Severity:** Medium
- **Status:** `PARTIALLY RESOLVED`
- **Description:**
  - **Ignored patterns still tracked (~58 MB):** [.gitignore](../../.gitignore#L136-L137) ignores `npc_heads_scan/` and `npc_bodies_scan/`, yet `8` large files remain tracked (`ha_v2.json`, `tien_v2.json`, `ha_v2.png`, `tien_v2.png` across both dirs, ~58 MB total).
  - **Large tracked videos (~31.2 MB):** [.gitignore](../../.gitignore#L119) only excludes root `/*.mp4`, leaving 3 large videos tracked in [docs/AI-Human-logs/](../AI-Human-logs/): `ha_v2_3d_godot.mp4` (11.32 MB), `tien_v2_3d_godot.mp4` (10.56 MB), `thuan_3d_godot.mp4` (9.31 MB).
  - **Tracked run logs missing from `.gitignore`:** [.gitignore](../../.gitignore#L49-L53) omits `/experiments/eval_godot/runs/*` and `/experiments/smoke/runs/*`, so `14` `metrics.jsonl` / `train.log` files plus `6` raw `.log` files in `experiments/results/godot_eval_20261111_052638/` (including 2.81 MB `yolo.log`) are tracked.
  - **Duplicate YOLO weights on disk:** `yolo26n_hospital_robot_best_map92.6.pt` (5.45 MB, SHA256 `60A279F9DDC63B99`) and unused `yolov8n.pt` (6.55 MB, SHA256 `F59B3D833E2FF32E`) are duplicated identically in both `models/...` and `sim_vision/python/`.
- **Affected:** [.gitignore](../../.gitignore#L49-L137), `sim_vision/godot/assets/textures/npc_*_scan/`, [docs/AI-Human-logs/](../AI-Human-logs/), `experiments/eval_godot/runs/`, `experiments/smoke/runs/`, `sim_vision/python/*.pt`.
- **Remediation:** Expand `.gitignore` for `experiments/**/runs/*` and `*.mp4`, untrack `.gitignore`-covered scan blobs (`git rm --cached`) with user consent, and keep one canonical YOLO weight path under `models/` — tracked in [Action P2.1](#12-prioritized-action-plan).
- **Resolution Evidence:** Expanded [.gitignore](../../.gitignore) (`experiments/eval_godot/runs/*`, `experiments/smoke/runs/*`, `experiments/results/**/*.log`, `**/*.mp4`, `*.onnx`, `/models_finetuned/**/*.{pt,onnx,...}`, `scratch/`) and untracked runtime logs via `git rm -r --cached` (preserving local files). Existing remote scan/MP4 assets (`npc_*_scan/`, `docs/AI-Human-logs/*.mp4`) and duplicate `.pt` weights left intact pending explicit owner approval to purge from git history.

---

### `AUD-18`: Dead 17-Ray LiDAR Still Raycasted Every Physics Step in Godot
- **Severity:** Low
- **Status:** `RESOLVED`
- **Description:** Although Engage V3 and Pure-Vision V2 use only 5-sector front-camera depth (`15` rays, `86.4°`), [sim_vision/godot/scripts/robot.gd](../../sim_vision/godot/scripts/robot.gd#L7-L155) still instantiates and updates the 17-ray `200°` LiDAR fan (`_lidar_rays`, `_setup_lidar_fan`, `get_lidar_readings`) on every physics step, and [main.gd](../../sim_vision/godot/scripts/main.gd#L345-L759) still transmits the unused `lidar` array over WebSocket to `rl_policy_server.py`.
- **Affected:** [sim_vision/godot/scripts/robot.gd](../../sim_vision/godot/scripts/robot.gd#L7-L155), [sim_vision/godot/scripts/main.gd](../../sim_vision/godot/scripts/main.gd#L345-L759).
- **Remediation:** Gate `_lidar_rays` creation/raycasting behind an opt-in debug flag or remove once legacy 31-D support is retired — tracked in [Action P2.2](#12-prioritized-action-plan).
- **Resolution Evidence:** Gated 17-ray LiDAR fan creation and raycasting behind `@export var enable_legacy_lidar: bool = false` in [robot.gd](../../sim_vision/godot/scripts/robot.gd) and [main.gd](../../sim_vision/godot/scripts/main.gd).

---

## 9. Compliance with Policies and Procedures

Assessed against `agents/rules/*`:

### `AUD-19`: `/agents` Constitutional Isolation Violation & Hygiene Gaps
- **Severity:** Medium
- **Status:** `RESOLVED`
- **Description:** [FOLDER_STRUCTURE.md §1.3](../../agents/rules/FOLDER_STRUCTURE.md#L32) mandates that `/agents` contain ONLY immutable rules, templates, and `agents/README.md`. Currently tracked inside git are [agents/rules/presentation_slidecraft_0.html](../../agents/rules/presentation_slidecraft_0.html) (179 KB HTML deck), [agents/rules/desktop.ini](../../agents/rules/desktop.ini), and [docs/references/desktop.ini](../references/desktop.ini) (`test_smoke.py:45-60` missed them because it checks a 4-filename blacklist). Additionally, `logs/.gitkeep` is missing (`FOLDER_STRUCTURE.md:185`), `scratch/` is omitted from `.gitignore` (holding stale `scratch/__pycache__/trace_step.cpython-312.pyc`), `experiments/generalization_test/` places 4 Python plotting/rendering scripts inside `experiments/` instead of `src/experiments/` or `scripts/`, and both notebooks (`finetune_asr_colab.ipynb`, `rename_session2_images_colab.ipynb`) skip `NN_` prefixing (`NAMING_CONVENTION.md`).
- **Affected:** [docs/shared/presentation_slidecraft_0.html](presentation_slidecraft_0.html), [.gitignore](../../.gitignore), `logs/`, `scratch/`, [tests/test_smoke.py](../../tests/test_smoke.py).
- **Remediation:** Relocate `presentation_slidecraft_0.html` out of `agents/rules/`, delete `desktop.ini`, add `logs/.gitkeep` and `scratch/` to `.gitignore`, and harden `test_smoke.py` `/agents` isolation check — tracked in [Action P2.1](#12-prioritized-action-plan).
- **Resolution Evidence:** Moved `presentation_slidecraft_0.html` to `docs/shared/`, deleted `desktop.ini` files and ignored `**/desktop.ini` + `scratch/`, created `logs/.gitkeep` + `data/raw/.gitkeep`, and hardened `test_smoke.py::test_constitutional_agents_isolation` (passed `4/4`).

---

### `AUD-20`: Documentation, Logging, Notebook & Commit Governance Gaps
- **Severity:** Low
- **Status:** `PARTIALLY RESOLVED`
- **Description:**
  - `MD_CONVENTION.md`: Only `7 / 29` non-`AI-Human-logs` Markdown files in `docs/` include the mandatory 7-field header (`Created`/`Last Updated`), [experiments/results/README.md](../../experiments/results/README.md) uses bare Markdown, `docs/phases/` and `docs/progress/` contain only `.gitkeep` + `README.md`, and active timestamps are stale (`2026-09-06` / `2026-10-21`).
  - `LOGGING_CHECKPOINT_RULES.md`: [notebooks/finetune_asr_colab.ipynb](../../notebooks/finetune_asr_colab.ipynb) runs training (`Seq2SeqTrainer`) in a notebook (§1 rule), `experiments/runs/registry.json` does not exist (§2/§8), [experiments/results/README.md](../../experiments/results/README.md) indexes only `rl_hospital/` while omitting 8+ tracked result dirs/files (`asr_*`, `baseline_phoasr_*`, `ft_best_*`, `engage_v3_eval.*`, `godot_eval_*`), and historical run dirs write flat `metrics.jsonl` + `train.log`. Both notebooks omit `NOTEBOOK_HEADER_CONVENTION.md` cells.
  - `COMMIT_CONVENTION.md`: `0 / 10` of the latest commits (`73abe02`..`5600a95`) contain the `Companion-Doc:` trailer, and 2 commits (`a8deb46`, `5600a95`) omit `<type>(<scope>): <subject>`.
- **Affected:** `docs/*.md`, [experiments/results/README.md](../../experiments/results/README.md), [notebooks/finetune_asr_colab.ipynb](../../notebooks/finetune_asr_colab.ipynb), [notebooks/rename_session2_images_colab.ipynb](../../notebooks/rename_session2_images_colab.ipynb).
- **Remediation:** Backfill 7-field headers when touching docs, index all outputs in `experiments/results/README.md`, create `registry.json` tracker, and enforce `Companion-Doc:` trailers going forward — tracked in [Action P2.3](#12-prioritized-action-plan).
- **Resolution Evidence:** Backfilled 7-field `MD_CONVENTION.md` headers & `2026-12-10` timestamps across all 17 edited docs + [experiments/results/README.md](../../experiments/results/README.md) (now indexes all active results); historical `VOICE_DATASET_EDA.md`, `notebooks/*.ipynb`, `registry.json`, and historical git commits remain untouched.

### Compliance Matrix

| Policy / Procedure | Compliance | Evidence / Gap | Related Finding |
| :--- | :--- | :--- | :--- |
| [CODEBASE_AUDIT.md](../../agents/rules/CODEBASE_AUDIT.md) | **Compliant (Pending Commit)** | Full `pytest` passes (`425 passed, 1 skipped`, `0` failures); `.import`/CRLF noise cleared; `room.tscn`/`npc_ha.tscn` preserved for commit review | [AUD-4](#aud-4-6-failing-automated-tests-in-live-pytest--orphaned-test-file), [AUD-9](#aud-9-dirty-godot-working-tree--scene--layout-entity-drift) |
| [FOLDER_STRUCTURE.md](../../agents/rules/FOLDER_STRUCTURE.md) | **Partial** | `/agents` isolation clean, `logs/.gitkeep` & `scratch/` fixed; collaborator scan/MP4 assets remain tracked | [AUD-16](#aud-16-git-repository-bloat-ignored-yet-tracked-binaries--duplicate-weights), [AUD-19](#aud-19-agents-constitutional-isolation-violation--hygiene-gaps) |
| [PYTORCH_FRAMEWORK_RULES.md](../../agents/rules/PYTORCH_FRAMEWORK_RULES.md) | **Compliant** | Dynamic device selection (`CUDA`/`MPS`/`CPU`) fixed in `train_phobert.py`; all `torch.load` runtime/inference calls use `weights_only=True` | [AUD-6](#aud-6-unsafe-torchload-without-weights_onlytrue), [AUD-8](#aud-8-voice-nlu--mock-hospital-map-drift) |
| [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md) | **Partial** | All 17 active/touched docs + `AUDIT_FULL_CODEBASE.md` compliant; `VOICE_DATASET_EDA.md` / legacy logs untouched | [AUD-7](#aud-7-severe-documentation-template-boilerplate--broken-link-drift), [AUD-20](#aud-20-documentation-logging-notebook--commit-governance-gaps) |
| [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md) | **Partial** | `experiments/results/README.md` indexed; Colab training notebook & `registry.json` unchanged | [AUD-20](#aud-20-documentation-logging-notebook--commit-governance-gaps) |
| [COMMIT_CONVENTION.md](../../agents/rules/COMMIT_CONVENTION.md) | **Partial** | Historical commits predate remediation; enforce `Companion-Doc:` on upcoming remediation commit | [AUD-20](#aud-20-documentation-logging-notebook--commit-governance-gaps) |

---

## 10. Detailed Risk Analysis

| Risk | Likelihood | Impact | Overall | Description & Mitigation | Related Finding |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Godot Floor 2/3 door navigation mismatch breaks real evals** | High | High | **High** | Drifted `DOORS` in `rl_controller.gd` (±0.35 m to +0.925 m) causes teacher/routing targets in Godot 3D to disagree with `room_floor2.tscn` and `hospital_layout.json`. Fix coordinates in `rl_controller.gd` immediately. | [AUD-3](#aud-3-godot-floor-2--3-doorway-coordinate-drift-in-rl_controllergd) |
| **Broken scene commit / dirty tree loss** | High | High | **High** | `room.tscn` currently instances untracked `npc_ha.tscn`; partial staging would break scene loading for collaborators. Reconcile working tree cleanly. | [AUD-9](#aud-9-dirty-godot-working-tree--scene--layout-entity-drift) |
| **Contributor / agent confusion from stale `YOLOv8` / `31-D` / LiDAR docs** | High | Med | **High** | New sessions or collaborators reading `README.md`, `SETUP.md`, or `RL_TRAINING_PLAN.md` may build on `YOLOv8` / `31-D` LiDAR assumptions instead of `YOLO26n` 17-class + `59-D` 5-sector depth. | [AUD-1](#aud-1-vision-model-drift-yolov8--yolov6-claims-vs-active-17-class-yolo26n), [AUD-2](#aud-2-rl-observationsensor-drift-59-d-vs-31-d29-d21-d-obs_dim31-collision--dead-lidar), [AUD-7](#aud-7-severe-documentation-template-boilerplate--broken-link-drift) |
| **Arbitrary code execution via pickle `torch.load`** | Low | High | **Moderate** | Loading untrusted OSNet/Pure-Vision checkpoints via `weights_only=False` or bare `torch.load` executes embedded pickles. Restrict to `weights_only=True`. | [AUD-6](#aud-6-unsafe-torchload-without-weights_onlytrue) |
| **Broken fresh setup due to missing deps & broken `.venv` symlink** | High | Med | **High** | Fresh environments miss `scipy`, `gradio`, `vieneu`, `underthesea`, and hit conflicting `requirements/` pins + broken macOS `sim_vision/python/.venv` symlink. | [AUD-11](#aud-11-divergent-requirement-files-missing-runtime-dependencies--dual-pytest-config), [AUD-12](#aud-12-broken-macos-venv-symlink-hardcoded-user-paths--godotgodot_bin-mismatch) |
| **Orphaned Godot/YOLO processes & VRAM exhaustion during training** | Med | Med | **Moderate** | Multi-env `train_godot_v3.py` fails to close log handles or escalate `terminate()` to `kill()`, and spawns 4 YOLO + 4 Godot instances by default. | [AUD-15](#aud-15-multi-env-godot-training-vram-pressure--process-lifecycle-leaks) |

---

## 11. Overall Project Health

| Dimension | Rating | Notes |
| :--- | :--- | :--- |
| **Core Runtime Functionality** | **Good** | Live 17-class `YOLO26n` + YuNet/OSNet + PhoASR + PhoBERT v2 + VieNeu-TTS + Engage V3 `59-D` stack works and ports are clean. |
| **Architecture Consistency** | **Good** | `rl_controller.gd` Floor 2/3 doors synced, `obs_dim=31` disambiguated, `rl_dashboard.py` & 8 scripts fixed to `experiments/train/runs/`. |
| **Documentation Accuracy** | **Good** | `README.md`, `SETUP.md`, `SETUP_FROM_HF.md`, `PURPOSE.md`, `OVERVIEW.md`, and active specs updated with working relative links. |
| **Security** | **Good** | Localhost bindings, zero hardcoded secrets, all runtime/inference `torch.load` calls use `weights_only=True`, and Gradio warns on `--share`/`0.0.0.0`. |
| **Dependency Health** | **Good** | `pyproject.toml`, `requirements/`, `sim_vision/python/requirements.txt`, `run.bat`, and `run.ps1` reconciled; broken macOS `.venv` removed. |
| **Test Suite** | **Good** | `425 passed, 1 skipped` (`426` collected, `0` failures) after resolving all 6 prior failures and adding `test_checkpoint_utils.py`. |
| **Performance & Repo Hygiene** | **Fair** | `.import` CRLF diffs cleared, runtime logs untracked, dead LiDAR gated off; optional collaborator scan/MP4 repo purge awaits owner decision. |
| **Governance Compliance** | **Fair** | `/agents` isolation clean & guarded, active 17 docs carry 7-field headers; historical docs/logs/commits & `room.tscn`/`npc_ha.tscn` preserved. |

---

## 12. Prioritized Action Plan

### P0 — Fix Now (Blocks Trust, Reproducibility & Security)
- **P0.1** Fix the `6` failing `pytest` assertions: sync `DOORS` in [rl_controller.gd](../../sim_vision/godot/scripts/rl_controller.gd#L43-L46), make [rl_dashboard.py](../../src/ui/rl_dashboard.py) search `experiments/train/runs/` (and fix `test_dashboard.py` fixtures), reconcile `test_doctor_channel_and_avoidance` reward assertion vs [hospital_env_pure_vision.py](../../src/training/hospital_env_pure_vision.py), and restore `data/raw/.gitkeep` (or update [test_smoke.py](../../tests/test_smoke.py)) — addresses [AUD-3](#aud-3-godot-floor-2--3-doorway-coordinate-drift-in-rl_controllergd), [AUD-4](#aud-4-6-failing-automated-tests-in-live-pytest--orphaned-test-file), [AUD-5](#aud-5-experimentsruns-relocation-broke-dashboard--8-evaluationtraining-scripts).
- **P0.2** Update the 8 legacy/eval scripts still pointing to empty `experiments/runs/` so they resolve `experiments/train/runs/` (or explicit `--ckpt`) cleanly — addresses [AUD-5](#aud-5-experimentsruns-relocation-broke-dashboard--8-evaluationtraining-scripts).
- **P0.3** Replace `weights_only=False` / bare `torch.load` with `weights_only=True` in [identity/models.py](../../sim_vision/python/identity/models.py#L81), [identity/osnet.py](../../sim_vision/python/identity/osnet.py#L485), and [scripts/rl/run_inference_pure_vision.py](../../scripts/rl/run_inference_pure_vision.py#L117) — addresses [AUD-6](#aud-6-unsafe-torchload-without-weights_onlytrue).
- **P0.4** Reconcile the dirty Godot working tree (`18` files): resolve `room.tscn` + untracked `npc_ha.tscn`, re-export `hospital_layout.json`, and revert spurious `.import`/CRLF churn — addresses [AUD-9](#aud-9-dirty-godot-working-tree--scene--layout-entity-drift).
- **P0.5** Truth-sync primary docs: rewrite stale `YOLOv8` / `31-D` / LiDAR / template boilerplate in [README.md](../../README.md), [SETUP_FROM_HF.md](../../SETUP_FROM_HF.md), [docs/README.md](../README.md), [docs/PURPOSE.md](../PURPOSE.md), [docs/OVERVIEW.md](../OVERVIEW.md), fix broken `CREATE_FOLDER_STRUCTURE_TEMPLATE.md` / `ML_PIPELINE_REFERENCE` links, and add `[STATUS: SUPERSEDED]` banners to [RL_TRAINING_PLAN.md](../RL_TRAINING_PLAN.md) & [guide.md](../guide.md) — addresses [AUD-1](#aud-1-vision-model-drift-yolov8--yolov6-claims-vs-active-17-class-yolo26n), [AUD-2](#aud-2-rl-observationsensor-drift-59-d-vs-31-d29-d21-d-obs_dim31-collision--dead-lidar), [AUD-7](#aud-7-severe-documentation-template-boilerplate--broken-link-drift).

### P1 — Next Iteration (Raises Reliability & Cross-Platform Portability)
- **P1.1** Consolidate dependency management: populate project metadata and optional dependencies in [pyproject.toml](../../pyproject.toml), deduplicate `pytest` config against [pytest.ini](../../pytest.ini), and reconcile missing runtime packages (`scipy`, `gradio`, `vieneu`, `underthesea`, etc.) across [requirements/base.txt](../../requirements/base.txt) and [sim_vision/python/requirements.txt](../../sim_vision/python/requirements.txt) — addresses [AUD-11](#aud-11-divergent-requirement-files-missing-runtime-dependencies--dual-pytest-config).
- **P1.2** Remove the broken macOS `sim_vision/python/.venv` symlink, normalize `GODOT_BIN` / `GODOT` env var support, guard macOS-only `DEFAULT_JAVA_HOME`, and replace personal `C:\Users\...` / `file:///C:/...` paths with relative paths — addresses [AUD-12](#aud-12-broken-macos-venv-symlink-hardcoded-user-paths--godotgodot_bin-mismatch).
- **P1.3** Fix [run_simulation.py](../../run_simulation.py) (`Any` import, duplicate `CHILD_PROCESSES.append`, `--rl-checkpoint` `29-D`→`59-D`/`21-D` help/default) and harden [train_godot_v3.py](../../src/training/train_godot_v3.py) (full RNG seeding, bounded Godot restarts, close log FDs, `wait`+`kill` cleanup) — addresses [AUD-10](#aud-10-launcher--trainer-bugs-run_simulationpy-train_godot_v3py), [AUD-15](#aud-15-multi-env-godot-training-vram-pressure--process-lifecycle-leaks).
- **P1.4** Fix `obs_dim=31` Legacy-vs-V3 collision in [rl_policy_server.py](../../sim_vision/python/rl_policy_server.py#L68), add `torch.cuda.is_available()` in [train_phobert.py](../../sim_vision/python/nlu/train_phobert.py#L54), fix room `315`/`302` collisions in [hospital_map.json](../../sim_vision/python/voice/hospital_map.json), and align docstrings (`detector.py`, `yolo_server.py`, `hospital_env_engage_v3.py`, `ppo_agent.py`) — addresses [AUD-1](#aud-1-vision-model-drift-yolov8--yolov6-claims-vs-active-17-class-yolo26n), [AUD-2](#aud-2-rl-observationsensor-drift-59-d-vs-31-d29-d21-d-obs_dim31-collision--dead-lidar), [AUD-8](#aud-8-voice-nlu--mock-hospital-map-drift).
- **P1.5** Archive superseded RL scripts out of active `src/training/` and replace `13` `sys.path.insert` hacks with proper package installs — addresses [AUD-13](#aud-13-large-legacy-rl-script-surface--syspathinsert-hacks).

### P2 — Polish (Hygiene, Performance & Governance Completeness)
- **P2.1** Clean repo hygiene: move `presentation_slidecraft_0.html` out of `agents/rules/`, delete `desktop.ini` files, add `logs/.gitkeep` and `scratch/` to `.gitignore`, ignore `experiments/**/runs/*`, deduplicate YOLO weights, and (with owner confirmation) untrack ~89 MB of `.gitignore`-violating scan textures/MP4s — addresses [AUD-16](#aud-16-git-repository-bloat-ignored-yet-tracked-binaries--duplicate-weights), [AUD-19](#aud-19-agents-constitutional-isolation-violation--hygiene-gaps).
- **P2.2** Gate or remove redundant 17-ray LiDAR raycasting in [robot.gd](../../sim_vision/godot/scripts/robot.gd) and [main.gd](../../sim_vision/godot/scripts/main.gd) — addresses [AUD-18](#aud-18-dead-17-ray-lidar-still-raycasted-every-physics-step-in-godot).
- **P2.3** Relocate orphaned [sim_vision/python/test_rl_hospital.py](../../sim_vision/python/test_rl_hospital.py), add smoke tests for `checkpoint_utils.py`/`run_simulation.py`/`detector.py`, backfill `MD_CONVENTION.md` 7-field headers on active docs, populate `experiments/results/README.md` & `registry.json`, and adopt `Companion-Doc:` commit trailers — addresses [AUD-4](#aud-4-6-failing-automated-tests-in-live-pytest--orphaned-test-file), [AUD-14](#aud-14-major-subsystems-with-zero-automated-tests), [AUD-20](#aud-20-documentation-logging-notebook--commit-governance-gaps).
- **P2.4** Add warning when `run_dashboard.py` is started with `--share` or `0.0.0.0` without Gradio auth — addresses [AUD-17](#aud-17-unauthenticated-local-websocket--gradio-endpoints).

Cross-reference: finding details in [§3](#3-code-quality)–[§9](#9-compliance-with-policies-and-procedures); master summary in [§2](#2-findings-summary).

---

## Self-review checklist (before finalizing)

- [x] All 7 required header fields present (`Created` and `Last Updated` in ISO 8601 `+07:00`)
- [x] TOC anchors resolve cleanly
- [x] Cross-reference links between summary ↔ detail ↔ action plan resolve
- [x] Metrics, line numbers, file paths, and `pytest` counts match verified session observations (`425 passed, 1 skipped` / `426` post-fix vs `408 passed, 6 failed, 1 skipped` / `415` pre-fix)
- [x] Pre-fix baseline audited read-only first; remediation verified cleanly in full `pytest` before updating status to `RESOLVED` / `PARTIALLY RESOLVED`
