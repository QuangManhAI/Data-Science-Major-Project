# VISION_DETECTOR_BENCHMARK_AND_INTEGRATION.md — EXP-02 Vision Detector Benchmark & T2b Runtime Integration

- **Motivation/Background**: Three YOLO26 person detectors (`v6` 17-class Sim, `M2` 17-class Sim+Real hybrid, and `T2b` 2-class Real-only) were available on [`ManhQuangAI/Robot-tics`](https://huggingface.co/ManhQuangAI/Robot-tics/tree/main/models/vision_three_detectors), while `antigravity` had upgraded the simulation to include **8** human-scanned 3D digital-twin patients (7 in [`room.tscn`](../../sim_vision/godot/scenes/room.tscn) + `Human` in [`main.tscn`](../../sim_vision/godot/scenes/main.tscn)). We needed an empirical answer on whether swapping `v6` -> `M2` or `T2b` requires RL retraining (`PPOHospital-EngageV3_best.pt`) and which detector should become the active runtime default.
- **Purpose**: Track the EXP-02 closed-loop Godot RL × Vision benchmark (`6 × 480 s` shifts per detector), the forensic log audit ruling out `SimClock` hangs, live runtime testing of `M2` vs `T2b`, switching default Vision weights to **`T2b.pt`**, and streamlining `room.tscn` to the **7** digital-twin patients (`Patient_06`–`Patient_12`) + 2 medical staff (plus `Human` in `main.tscn` = 8 twins).
- **Overview Pipeline**: Download `M2.pt` & `T2b.pt` -> verify class IDs (`0=patient`, `1=doctor`, no COCO remap) -> wire `--yolo-model` into [`train_godot_v3.py`](../../src/training/train_godot_v3.py) -> build crash/sleep-safe sequential runner & analyzer ([`run_benchmark.py`](../../experiments/vision_rl_benchmark/run_benchmark.py), [`analyze_benchmark.py`](../../experiments/vision_rl_benchmark/analyze_benchmark.py)) -> run 6 × 480 s lockstep Godot shifts per detector -> audit `godot_eval0.log` & `train.log` -> test live simulation -> integrate **`T2b.pt`** default + clean `room.tscn`.
- **Detailed Plan**: §1 Status Overview; §2 EXP-02 Closed-Loop Benchmark & Forensic Audit; §3 Live Runtime Integration (`T2b` Default & 8 Digital-Twin Lobby); §4 Chronological Activity Log; §5 Open Follow-Up & Verification Checklist.
- **References**: [`agents/templates/PROGRESS_STATUS_TEMPLATE.md`](../../agents/templates/PROGRESS_STATUS_TEMPLATE.md), [`docs/experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`](../experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md), [`experiments/vision_rl_benchmark/summary.json`](../../experiments/vision_rl_benchmark/summary.json), [HF `models/vision_three_detectors/README.md`](https://huggingface.co/ManhQuangAI/Robot-tics/blob/main/models/vision_three_detectors/README.md), [`run_simulation.py`](../../run_simulation.py), [`sim_vision/python/detector.py`](../../sim_vision/python/detector.py), [`sim_vision/godot/scenes/room.tscn`](../../sim_vision/godot/scenes/room.tscn).
- **Created**: 2026-12-18T18:20:00+07:00
- **Last Updated**: 2026-12-23T11:30:00+07:00

---

## Status Overview

- **Governing Docs**: [`docs/experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`](../experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md), [`docs/reports/domains/01_VISION_AND_IDENTITY.md`](../reports/domains/01_VISION_AND_IDENTITY.md)
- **Current Lifecycle State**: `[STATUS: COMPLETED]`
- **Primary Assignee**: Antigravity Execution Agent + TDV

---

## 1. EXP-02 Closed-Loop Benchmark & Forensic Audit (`room.tscn`, `n = 6` × `480 s` shifts)

Evaluated zero-shot drop-in performance of `PPOHospital-EngageV3_best.pt` (`59-D -> 4-D`) across all three detectors in full lockstep Godot (`--eval-envs 1`, `--seed 100` [`M2` shifts 2–6 auto-resumed at `--seed 101`], real `PhoASR LoRA v2` + `PhoBERT v2` NLU + `YuNet + OSNet x0.25`):

| Detector | Score (↑) | Helped / Shift (↑) | Wasted Asks (↓) | Collisions (↓) | Stagnation (↓) | Live YOLO `infer_ms` | Rear ReID Matches (`học thêm mẫu`) | Gate (`<= 15%` vs `v6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v6` (`YOLO26n`, 17-cls Sim)** | `-20.51 ± 23.55` | `0.33 ± 0.74` | **`0.17`** | `11.50` | `6.67` | `62.85 ms` (`n=55,485`) | `97` | Baseline |
| **`M2` (`YOLO26n`, 17-cls Hybrid)** | **`+15.12 ± 14.55`** | **`2.00 ± 1.16`** | `1.33` | `3.67` | `1.50` | `56.16 ms` (`n=50,326`) | `257` (`2.6×`) | **`PASS_NO_RETRAIN`** |
| **`T2b` (`YOLO26s`, 2-cls Real)** | **`+25.17 ± 8.59`** | **`2.83 ± 0.69`** | `1.67` | **`2.67`** | **`0.83`** | `31.54 ms`* (`n=47,454`) | **`367` (`3.8×`)** | **`PASS_NO_RETRAIN`** |

*Note:* All `±` values use population std **`ddof=0`** (`~8.7%` smaller than `ddof=1` for `n=6`). `*`Laptop GPU power throttling cut `T2b` shifts 3–6 wall times to `573–649 s` (vs `1,557–1,864 s` in shifts 1–2 and `1,446–2,557 s` in `v6`/`M2`), explaining why larger `YOLO26s` (`T2b`) averaged lower `infer_ms` than `YOLO26n` (`v6`).

- **RL Retraining Answer**: **No RL retraining or fine-tuning is needed.** Both `M2` and `T2b` exceed the pre-registered `<= 15%` degradation gate cleanly.
- **Forensic Log Audit (`godot_eval0.log` + `train.log`)**:
  - **Zero crashes / restarts**: `0` Godot restarts across all three `train.log` files.
  - **Identical `SimClock` timeout counts**: Exactly **2** `"chờ server quá 30000 ms, bỏ chờ"` warnings occurred in `v6`, **2** in `M2` (`1` + `1`), and **2** in `T2b` — ruling out `SimClock` IPC timeouts or machine-specific hangs as the cause of `v6`'s drop. (The `40` `"timeout"` hits in `v6` vs `10` in `M2` and `5` in `T2b` were `[ESCORT_DEBUG] >>> RL Inference: timeout suppressed` roam-timer messages.)
  - **Root cause**: The simulation on `antigravity` now spawns **8/15 NPCs** (pre-`b5df13d` total; **7** in `room.tscn` `Patient_06..12` + `Human`/`patient_m02` in `main.tscn`) with photorealistic 3D human scans (`patient_m02`, `tien_v2`, `human_m06`, `thuan`, `ha_v2`, `vuong`, `nhat_v2`, `lac` + pasted face textures). Because `v6` scores only `5.8%` mAP@50 on Real human textures, `v6` dropped rear-camera escort tracking (`97` matches vs `257` on `M2` and `367` on `T2b`).

---

## 2. Live Simulation Findings & Runtime Changes

1. **Switched Default Vision Detector from `M2` to `T2b`**:
   - Live demo testing with **`M2`** misclassified white-shirt patients as `doctor`.
   - Switched priority order in [`run_simulation.py`](../../run_simulation.py) (`--yolo-model` supports `t2b`, `m2`, `v6`, or `.pt` path) and [`sim_vision/python/detector.py`](../../sim_vision/python/detector.py) (`DEFAULT_YOLO_PATH`) to **`T2b.pt` → `M2.pt` → `v6` → COCO**.
   - Live inference with **`T2b.pt`** completed Floor 1 and Floor 2 elevator escorts (`Human` -> `room_205` with `324/329` rear ReID matches; `Patient_10` / `vuong` -> `room_110`).
2. **Removed Un-Upgraded CG Patient NPCs from `room.tscn`**:
   - Removed the 5 legacy CG patient instances (`Patient_01`–`Patient_05`) and their `ext_resource` declarations (`58`–`62`) from [`sim_vision/godot/scenes/room.tscn`](../../sim_vision/godot/scenes/room.tscn), retaining only the **8 human-scanned digital-twin patients** (`Human` in [`main.tscn`](../../sim_vision/godot/scenes/main.tscn) + `Patient_06`–`Patient_12`) plus `MedicalStaffNurse` and `MedicalStaffDoctor`.
3. **Live-Mode RAM/CPU OOM Fix (`57a9f99`)**:
   - Diagnosed `alloc_static` (`signal 11` / `3221225477`) at [`vision_client.gd:124`](../../sim_vision/godot/scripts/vision_client.gd#L124) (line `123` pre-`57a9f99`) and added `if pending_count() == 0:` backpressure at [`vision_client.gd:88`](../../sim_vision/godot/scripts/vision_client.gd#L88) in non-lockstep mode.

---

## 3. Chronological Activity Log

- **2026-12-17T19:30–23:56**: Downloaded `M2.pt` & `T2b.pt` from `ManhQuangAI/Robot-tics`, restored missing `PhoBERT-base-v2-hospital-nlu` tokenizer/metadata files from `TDV/PhoBERT-base-v2-hospital-nlu-vi`, added `--yolo-model` & `os.fsync()`/auto-resume durability (`e599678`, `afefa11`), completed `v6` (`6/6`) + `M2` (`1/6`).
- **2026-12-18T10:07–14:25**: Resumed and completed `M2` (`6/6`) and `T2b` (`6/6`) in lockstep Godot; generated [`summary.json`](../../experiments/vision_rl_benchmark/summary.json), `experiments/vision_rl_benchmark/figures/fig_vision_rl_benchmark.png` *(generated local plot, gitignored)*, and [`EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`](../experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md).
- **2026-12-18T15:51–16:13**: Fixed Godot live-mode frame backlog OOM (`vision_client.gd`), initially integrated `M2` default (`57a9f99`), and ran forensic audit confirming `0` crashes and identical `2` `SimClock` timeouts across `v6`/`M2`/`T2b`.
- **2026-12-18T16:29–16:45**: Switched default Vision detector to **`T2b.pt`**, removed the 5 un-upgraded CG patients (`Patient_01`–`Patient_05`) from `room.tscn`, verified `pytest tests/ -q` (`100%` pass) and headless Godot load (exit `0`), and diagnosed `Patient_10` (`vuong`) physical wedging in live `godot.log`.

---

## 4. Open Follow-Up & Verification Checklist

- **Open Follow-Up (Physics/Navigation)**: In `logs/godot.log` (`t=385–520s`), `Patient_10` (`vuong`) got wedged against the corridor bench/wall (`(6.28, 1.18)`) during `make_way()` due to the off-center `BoxShape3D` in [`npc_vuong.tscn`](../../sim_vision/godot/scenes/props/npc_vuong.tscn) and missing slide-out fallback during pardon in [`hospital_npc.gd`](../../sim_vision/godot/scripts/hospital_npc.gd). Recommended next fix: switch to a centered cylinder/capsule collider and add a lateral slide fallback when `_is_pardoning` makes zero progress.
- **Verification Completed**:
  - [x] `py_compile` clean across `run_simulation.py`, `sim_vision/python/detector.py`, `src/training/train_godot_v3.py`, `run_benchmark.py`, and `analyze_benchmark.py`.
  - [x] `detector.DEFAULT_YOLO_PATH` verified resolving to `models/vision_three_detectors/real_T2b/T2b.pt`.
  - [x] `Godot_v4.7.2-stable_win64_console.exe --headless --path sim_vision/godot --quit` exited with code `0`.
  - [x] `pytest tests/ -q`: 100% passed.
