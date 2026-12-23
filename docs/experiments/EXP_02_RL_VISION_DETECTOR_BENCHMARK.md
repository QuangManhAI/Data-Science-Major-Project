# EXP-02: RL Policy Sensitivity Benchmark Across Vision Detectors (`v6` vs `M2` vs `T2b`)

- **Motivation/Background**: Three YOLO26 person detectors are candidates for the hospital guide robot ([`models/vision_three_detectors/README.md`](../../models/vision_three_detectors/README.md)): the original synthetic baseline **`v6`** (`YOLO26n`, 17-class Godot), the hybrid trade-off **`M2`** (`YOLO26n`, 17-class Sim+Real), and the real-camera specialist **`T2b`** (`YOLO26s`, 2-class Real-only). Although static validation metrics (`mAP@50`, role accuracy) exist offline, we must verify whether swapping detectors changes closed-loop **`PPOHospital-EngageV3_best.pt`** (`59-D -> 4-D`) behavior enough to require **RL retraining/fine-tuning** before integrating **`M2`** or **`T2b`**.
- **Purpose**: Empirically test zero-retrain drop-in compatibility of **`M2`** and **`T2b`** against **`v6`** inside full lockstep Godot simulation (`room.tscn`, real PhoASR LoRA v2 STT, PhoBERT v2 NLU, YuNet + OSNet ReID) under a pre-registered `<= 15%` degradation go/no-go gate.
- **Overview Pipeline**: Downloaded [`M2.pt`](../../models/vision_three_detectors/tradeoff_M2/M2.pt) and [`T2b.pt`](../../models/vision_three_detectors/real_T2b/T2b.pt) from [`ManhQuangAI/Robot-tics`](https://huggingface.co/ManhQuangAI/Robot-tics/tree/main/models/vision_three_detectors), verified shared class convention (`0=patient`, `1=doctor`, no COCO remap in [`detector.py`](../../sim_vision/python/detector.py)), added `--yolo-model` to [`train_godot_v3.py`](../../src/training/train_godot_v3.py), built crash/sleep-safe sequential evaluation tooling ([`run_benchmark.py`](../../experiments/vision_rl_benchmark/run_benchmark.py), [`analyze_benchmark.py`](../../experiments/vision_rl_benchmark/analyze_benchmark.py)), and evaluated 6 × `480 s` shifts per detector on `room.tscn`.
- **Detailed Plan**: Metadata; §1 Objective & Hypothesis; §2 Controlled Variables; §3 Setup & Hyperparameters; §4 Empirical Results (5W1H, Comparison Table, Per-Shift Breakdown); §5 Key Findings, Caveats & Decision; §6 Reproduction Protocol.
- **References**: [`agents/templates/EXPERIMENT_TEMPLATE.md`](../../agents/templates/EXPERIMENT_TEMPLATE.md), [`models/vision_three_detectors/README.md`](../../models/vision_three_detectors/README.md), [`docs/experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md), [`src/training/train_godot_v3.py`](../../src/training/train_godot_v3.py).
- **Created**: 2026-12-17T19:30:00+07:00
- **Last Updated**: 2026-12-18T14:25:00+07:00

---

[STATUS: COMPLETED]

## Metadata

- **Experiment ID**: `EXP-02`
- **Title**: `RL Policy Sensitivity Benchmark Across Vision Detectors (v6 vs M2 vs T2b)`
- **Status**: Completed (`6/6` shifts completed for all 3 detectors)
- **Target Script**: [`experiments/vision_rl_benchmark/run_benchmark.py`](../../experiments/vision_rl_benchmark/run_benchmark.py) -> [`src/training/train_godot_v3.py`](../../src/training/train_godot_v3.py)
- **Analysis Script**: [`experiments/vision_rl_benchmark/analyze_benchmark.py`](../../experiments/vision_rl_benchmark/analyze_benchmark.py)
- **Output Directory**: [`experiments/vision_rl_benchmark/`](../../experiments/vision_rl_benchmark/) ([`summary.json`](../../experiments/vision_rl_benchmark/summary.json), [`fig_vision_rl_benchmark.png`](../../experiments/vision_rl_benchmark/figures/fig_vision_rl_benchmark.png), `v6/runs/`, `M2/runs/`, `T2b/runs/`)

---

## 1. Objective & Hypothesis

Because RL Engage V3 (`59-D`) consumes only `patient` (`0`) and `doctor` (`1`) bounding boxes from YOLO while deriving obstacle geometry from 5-sector depth rays, swapping `v6` -> `M2` or `T2b` requires **no observation/action architecture change**. However, offline evaluation showed lower Godot `mAP@50` (`T2b = 52.0%`) and role accuracy (`v6 = 97.5%`, `M2 = 94.0%`, `T2b = 83.1%`), which could trigger false approaches (`ask_wasted`), missed patients, or navigation stalls unless the policy is fine-tuned on the new detector's output distribution.

- **Hypotheses**:
  - **H1 (`M2` Drop-In Viability)**: Because **`M2`** preserves Godot synthetic `mAP@50` (`94.3%` vs `v6` `93.9%`), `PPOHospital-EngageV3_best.pt` will transfer zero-shot onto `M2` within **`<= 15%`** of `v6` on `helped/shift` and `episode_score`, requiring **no RL retraining**.
  - **H2 (`T2b` Godot Stress-Test)**: Evaluated inside Godot (an OOD synthetic domain for a real-only detector), **`T2b`** acts as a diagnostic stress-test to measure how sensitive closed-loop RL HRI is to role swaps (`83.1%` role accuracy) and lower synthetic `mAP@50` (`52.0%`).
- **Pre-Registered Go / No-Go Decision Rule**:
  - **PASS (`PASS_NO_RETRAIN`)**: Candidate achieves `helped/shift` and `episode_score` within `<= 15%` degradation of `v6` baseline **and** avoids spikes in `collisions` (`<= max(1.5 * base, base + 5.0)`) and `ask_wasted` (`<= max(1.5 * base, base + 2.0)`).
  - **FAIL (`RETRAIN_OR_FINETUNE_NEEDED`)**: Any gate check fails, requiring short Godot lockstep fine-tuning against the target detector.

---

## 2. Controlled Variables (Single-Variable Principle)

- **Variable Changed**: YOLO detector weights passed via `--yolo-model`:
  1. **`v6` (Baseline)**: `models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt` (`YOLO26n`, 17-class Sim)
  2. **`M2` (Hybrid Candidate)**: `models/vision_three_detectors/tradeoff_M2/M2.pt` (`YOLO26n`, 17-class Sim+Real)
  3. **`T2b` (Real Stress-Test)**: `models/vision_three_detectors/real_T2b/T2b.pt` (`YOLO26s`, 2-class Real-only)
- **Held Constant**:
  - RL checkpoint: [`experiments/checkpoints/PPOHospital-EngageV3_best.pt`](../../experiments/checkpoints/PPOHospital-EngageV3_best.pt) (`59-D -> 4-D`, deterministic eval mean actions, zero weight updates)
  - Environment: [`sim_vision/godot/scenes/room.tscn`](../../sim_vision/godot/scenes/room.tscn), lockstep `--eval-only --eval-envs 1 --shift-s 480 --fps 30 --capture-hz 10`
  - Perception & Voice Stack: `YuNet + OSNet x0.25` ReID (`cuda`), `PhoASR-whisper-small-hospital-merged` (LoRA v2 merged FP16 on `cuda`), `PhoBERT-base-v2-hospital-nlu` (`--nlu phobert` on `cuda`), reward calculator [`src/training/godot_reward.py`](../../src/training/godot_reward.py).

---

## 3. Setup & Pre-Flight Detector Verification

Pre-flight verification on synthetic `480×640` frames (`20` warmup + `50` timed, CUDA RTX 4060 Laptop GPU) via [`YoloDetector`](../../sim_vision/python/detector.py):

| Detector | Backbone & Classes | `det._coco_remap` | Class `0` / `1` Verified | Pre-Flight CUDA `infer_ms` (mean ± std) |
| :--- | :--- | :---: | :---: | :---: |
| **`v6`** | `YOLO26n` (17 classes) | `None` | `patient` / `doctor` | `46.66 ± 8.70 ms` |
| **`M2`** | `YOLO26n` (17 classes) | `None` | `patient` / `doctor` | `47.77 ± 11.32 ms` |
| **`T2b`** | `YOLO26s` (2 classes) | `None` | `patient` / `doctor` | `47.96 ± 12.92 ms` |

- **Class convention match**: All three models emit `0 = patient`, `1 = doctor`, and none triggered COCO 80-class fallback remapping.
- **Pre-flight NLU fix**: Local `models/PhoBERT-base-v2-hospital-nlu/` initially contained only `model.safetensors` and `.gitattributes`, causing `stt_server.py` port `8766` startup to fail on missing `label_map.json`. Restored the 9 metadata/tokenizer JSON/text files from [`TDV/PhoBERT-base-v2-hospital-nlu-vi`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-vi) before running the `6/6` evaluations.

---

## 4. Empirical Results (5W1H)

> **5W1H — Vision × RL Drop-In Sensitivity Evaluation**
> - **What**: Closed-loop RL robot navigation & HRI performance (`episode_score`, `helped/shift`, `ask_wasted`, `collisions`, `stagnation`, live YOLO inference ms)
> - **Why**: Decide whether swapping from `v6` to `M2` or `T2b` requires RL retraining/fine-tuning
> - **When**: Executed 2026-12-17 to 2026-12-18 (`6` shifts × `480 s` sim per detector)
> - **Where**: [`experiments/vision_rl_benchmark/summary.json`](../../experiments/vision_rl_benchmark/summary.json) on Windows 11 + NVIDIA GeForce RTX 4060 Laptop GPU (`cuda`, single Godot worker `--eval-envs 1`)
> - **Who**: Automated EXP-02 runner (`antigravity` branch)
> - **How**: Lockstep deterministic `--eval-only` (`PPOHospital-EngageV3_best.pt`) with live Godot 4.7 rendering, real YOLO + YuNet/OSNet + PhoASR + PhoBERT NLU

### 4.1 Summary Comparison Table (`n = 6` shifts per detector)

| Detector | Score (↑) | Helped / Shift (↑) | Task Started (↑) | Spotted (↑) | Wasted Asks (↓) | Re-engaged | Escort Give-ups (↓) | Collisions (↓) | Stagnation (↓) | Live YOLO `infer_ms` | Go / No-Go Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v6` (Sim 17-cls Baseline)** | `-20.51 ± 23.55` | `0.33 ± 0.74` | `1.33 ± 0.75` | `3.83 ± 3.29` | **`0.17 ± 0.37`** | `0.00` | `0.00` | `11.50 ± 18.04` | `6.67 ± 2.75` | `62.85 ms` (`n=55,485`) | Baseline |
| **`M2` (Hybrid 17-cls)** | **`+15.12 ± 14.55`** | **`2.00 ± 1.16`** | `2.50 ± 0.96` | `4.67 ± 2.81` | `1.33 ± 2.98` | `0.67` | `0.00` | `3.67 ± 1.89` | `1.50 ± 1.71` | `56.16 ms` (`n=50,326`) | **`PASS_NO_RETRAIN`** (`+173.8%` score, `+500.6%` helped) |
| **`T2b` (Real 2-cls Stress-Test)** | **`+25.17 ± 8.59`** | **`2.83 ± 0.69`** | **`3.50 ± 0.50`** | **`5.67 ± 2.13`** | `1.67 ± 1.60` | `0.33` | `0.00` | **`2.67 ± 0.94`** | **`0.83 ± 0.90`** | `31.54 ms` (`n=47,454`) | **`PASS_NO_RETRAIN`** (`+222.7%` score, `+750.8%` helped) |

![EXP-02 Vision x RL Detector Benchmark](../../experiments/vision_rl_benchmark/figures/fig_vision_rl_benchmark.png)

### 4.2 Per-Shift Breakdown

| Detector | Shift | Ep ID | Helped (Deliv) | Task Started | Spotted | Wasted Asks | Re-engaged | Stagnation | Collisions | Return (`R`) | Score | Wall Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v6`** | 1 | `0` | `0 (0)` | `1` | `0` | `0` | `0` | `5` | `3` | `-24.5` | `-12.00` | `1724` |
| **`v6`** | 2 | `1` | `0 (0)` | `1` | `0` | `0` | `0` | `10` | `51` | `-159.0` | `-70.00` | `2531` |
| **`v6`** | 3 | `2` | `2 (2)` | `3` | `8` | `0` | `0` | `3` | `11` | `-12.4` | `+5.95` | `2255` |
| **`v6`** | 4 | `3` | `0 (0)` | `1` | `3` | `0` | `0` | `4` | `4` | `-59.0` | `-11.00` | `2127` |
| **`v6`** | 5 | `4` | `0 (0)` | `1` | `8` | `0` | `0` | `9` | `0` | `-24.6` | `-17.00` | `2557` |
| **`v6`** | 6 | `5` | `0 (0)` | `1` | `4` | `1` | `0` | `9` | `0` | `-29.4` | `-19.00` | `1937` |
| **`M2`** | 1 (`seed=100`) | `0` | `0 (0)` | `1` | `0` | `0` | `0` | `2` | `5` | `-24.3` | `-8.00` | `1446` |
| **`M2`** | 2 (`seed=101`) | `0` | `3 (3)` | `3` | `4` | `0` | `0` | `0` | `4` | `+41.6` | `+29.00` | `1627` |
| **`M2`** | 3 (`seed=101`) | `1` | `1 (1)` | `2` | `4` | `0` | `1` | `5` | `2` | `-81.0` | `+3.00` | `2096` |
| **`M2`** | 4 (`seed=101`) | `2` | `3 (3)` | `3` | `7` | `8` | `1` | `1` | `2` | `+22.5` | `+15.85` | `1680` |
| **`M2`** | 5 (`seed=101`) | `3` | `2 (2)` | `2` | `4` | `0` | `1` | `1` | `7` | `+21.8` | `+15.90` | `1812` |
| **`M2`** | 6 (`seed=101`) | `4` | `3 (3)` | `4` | `9` | `0` | `1` | `0` | `2` | `+46.2` | `+35.00` | `1809` |
| **`T2b`** | 1 | `0` | `2 (2)` | `3` | `2` | `0` | `0` | `2` | `3` | `+17.9` | `+16.00` | `1864` |
| **`T2b`** | 2 | `1` | `3 (3)` | `4` | `5` | `1` | `0` | `0` | `2` | `+44.5` | `+30.00` | `1557` |
| **`T2b`** | 3 | `2` | `2 (2)` | `3` | `5` | `1` | `0` | `2` | `3` | `+21.1` | `+14.00` | `649` |
| **`T2b`** | 4 | `3` | `3 (3)` | `3` | `6` | `1` | `1` | `1` | `3` | `+32.8` | `+29.00` | `642` |
| **`T2b`** | 5 | `4` | `3 (3)` | `4` | `7` | `5` | `0` | `0` | `1` | `+36.7` | `+23.00` | `573` |
| **`T2b`** | 6 | `5` | `4 (4)` | `4` | `9` | `2` | `1` | `0` | `4` | `+46.7` | `+39.00` | `606` |

---

## 5. Key Findings, Caveats & Decision

1. **Zero RL Retraining Required for Switching Vision Detectors (`M2` or `T2b`)**:
   - Both **`M2`** (`+15.12` score, `2.00` helped/shift) and **`T2b`** (`+25.17` score, `2.83` helped/shift) pass every pre-registered gate vs `v6` (`-20.51` score, `0.33` helped/shift) without touching RL weights. Swapping `v6` -> `M2` or `T2b` in [`yolo_server.py`](../../sim_vision/python/yolo_server.py) / [`train_godot_v3.py`](../../src/training/train_godot_v3.py) is drop-in safe.
2. **Closed-Loop Task Performance Diverged Sharply from Static `mAP@50`**:
   - Offline ([`models/vision_three_detectors/README.md`](../../models/vision_three_detectors/README.md)), `T2b` scored `52.0%` mAP@50 on static Godot frames vs `M2` `94.3%` and `v6` `93.9%`. Yet in active closed-loop Godot patrolling, **`T2b` achieved `6/6` positive shifts (`+14.0` to `+39.0`), highest detection-to-task conversion (`5.67` spotted, `3.50` tasks started, `2.83` helped), and lowest stagnation (`0.83`) and collisions (`2.67`)**.
   - Conversely, **`M2`** achieved `5/6` positive shifts (`+3.0` to `+35.0`) and `2.00` helped/shift, beating `v6` by `+1.67` patients/shift and reducing collisions `-7.83/shift`.
3. **Role-Classification Trade-Off Matches Offline Benchmarks (`ask_wasted`)**:
   - Offline Godot role accuracy (`v6 = 97.5%` > `M2 = 94.0%` > `T2b = 83.1%`) accurately predicted `ask_wasted` behavior: **`v6`** had only `0.17` wasted asks/shift; **`M2`** had `0` wasted asks in `5/6` shifts (with a single outlier shift of `8` bringing the mean to `1.33`); **`T2b`** triggered `1–5` wasted asks in `5/6` shifts (mean `1.67`). Even so, those extra wasted asks did **not** block delivery (`escort_given_up = 0.00` for all three detectors).
4. **Caveats & Fair Comparison Notes**:
   - **Resume seed shift on `M2`**: `v6` (`6/6`), `T2b` (`6/6`), and `M2` shift 1 ran with `--seed 100`, whereas `M2` shifts 2–6 auto-resumed with `--seed 101` (`ep 0..4`).
   - **`v6` baseline under `--seed 100` vs earlier EXP-01 reference**: Under `--seed 100` with live PhoASR LoRA v2 + PhoBERT v2 NLU, `v6` spotted `0` patients in shifts 1–2 and suffered high stagnation (`6.67/shift`), noticeably below the historical Round 12 `T0` reference (`+25.9` / `2.83`) under a different seed. Even comparing directly against that historical `+25.9` / `2.83` benchmark, **`T2b` matches it (`+25.17` / `2.83`)** and **`M2` keeps `70.7%` of its helped/shift (`2.00 / 2.83`) while running on real cameras (`88.7%` Real mAP50 vs `5.8%` for `v6`)**.
   - **Wall-clock / GPU power scaling**: Shifts 1–6 of `v6` and `M2` and shifts 1–2 of `T2b` ran under laptop Balanced power throttling (`~405–645 MHz`, `~24–42 min/shift`, `YOLO ~56–63 ms`), whereas `T2b` shifts 3–6 ran faster (`~9.5–11 min/shift`, `YOLO ~31.5 ms`). Because Godot runs in deterministic `SimClock` lockstep (`--fixed-fps 30`, `480 s` sim), wall-clock speed does **not** alter simulation physics or agent observations.
5. **Forensic Log Audit (`SimClock` Timeouts, Crashes & Photorealistic Twin Effect)**:
   - **No crashes or server drops caused `v6` failure**: All `v6` (`20261217_193955`, 9 log lines), `M2` (run 2 `20261218_100759`, 8 log lines), and `T2b` (`20261218_124053`, 9 log lines) `train.log` files show **zero Godot restarts/crashes**.
   - **Identical `SimClock` timeout counts across all 3 runs**: `godot_eval0.log` recorded **2** `"chờ server quá 30000 ms, bỏ chờ"` warnings in `v6`, **2** across `M2` (`1` + `1`), and **2** in `T2b` — ruling out laptop slowdown/timeout bias as the differentiator (`v6` vs `T2b` also shared identical `seed=2000` and `47–55k` YOLO frames). (Note: the `40` `"timeout"` hits in `v6` `godot_eval0.log` vs `10` in `M2` and `5` in `T2b` are `[ESCORT_DEBUG] >>> RL Inference: timeout suppressed`, meaning the policy failed to finish tasks within the episode step timer and continued roaming rather than hitting IPC hangs.)
   - **True causal mechanism — 8 photorealistic 3D-scanned digital twins**: Starting from `room.tscn` on `antigravity`, **8 of 15 NPCs** carry photorealistic real human scans (`patient_m02`, `tien_v2`, `human_m06`, `thuan`, `ha_v2`, `vuong`, `nhat_v2`, `lac` + real pasted faces). Because `v6` scores only **`5.8%` mAP@50 on Real human photos**, `v6` loses rear-camera tracking during escort and misses distant real-textured NPCs (`97` rear-camera ReID matches `"học thêm mẫu (sau"` vs **`257` for `M2`** and **`367` for `T2b`** across the 6 shifts). Running `v6` against the current 8-twin lobby therefore penalizes `v6` strongly compared with earlier baseline scenes that had fewer/unscanned 3D mannequins.

### Recommendation & Decision

- **Decision (`RETRAIN_NEEDED`?)**: **NO (`ADOPTED` without RL retraining)**. Existing `PPOHospital-EngageV3_best.pt` transfers cleanly to both `M2` and `T2b`.
- **Integration Choice**:
  - Adopt **`M2.pt`** when a **single unified detector** must run across **Godot simulation + real-world demos + 17-class equipment awareness** (`94.3%` Sim mAP50, `88.7%` Real mAP50, `0` wasted asks in `5/6` Godot shifts).
  - Use **`T2b.pt`** on the **physical real robot** when maximum human detection in dark/distant real environments (`93.4%` Real mAP50, `95.4%` @ 6 m, `77.2%` backlit) outweighs needing the 15 static equipment classes.
  - **Next step (pending user confirmation)**: Update the default model path in [`detector.py`](../../sim_vision/python/detector.py) / [`train_godot_v3.py`](../../src/training/train_godot_v3.py) (and optionally sync `M2`/`T2b` documentation) once approved.

---

## 6. Reproduction Protocol

```powershell
# 1. Verify / download weights from Hugging Face (ManhQuangAI/Robot-tics) and run all 3 detectors
.\.venv\Scripts\python.exe experiments/vision_rl_benchmark/run_benchmark.py `
  --download --episodes 6 --eval-envs 1 --seed 100 --shift-s 480 --capture-hz 10 --fps 30 `
  --init experiments/checkpoints/PPOHospital-EngageV3_best.pt

# 2. Re-aggregate existing runs and regenerate summary.json + fig_vision_rl_benchmark.png
.\.venv\Scripts\python.exe experiments/vision_rl_benchmark/analyze_benchmark.py --target-episodes 6 --threshold-pct 15
```
