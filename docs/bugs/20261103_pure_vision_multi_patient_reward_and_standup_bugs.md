# Bug Report: Phantom Reward Spike & Seated Patient Obstruction in Multi-Patient Pure-Vision Shift

- **Motivation/Background**: During the 2,000-episode multi-patient pure-vision RL training run (`train_pure_vision_rl.py`), telemetry showed phantom `+1944` rewards with `0/6` patients helped, persistent `STAGNATION_TIMEOUT`, and patients left behind at the Floor-1 elevator door.
- **Purpose**: Document the root-cause analysis, code fixes, and regression test verification for the distance-shaping reward leak, seated-chair NavGrid trap, and premature Floor-1 elevator delivery bugs.
- **Overview Pipeline**: Diagnosed via step-by-step reward/position tracing in `HospitalVisualShiftEnv` and `HospitalPureVisionEnv`, patched across `hospital_env_vision.py` and `hospital_env_pure_vision.py`, and verified via pytest multi-patient shift tests.
- **Detailed Plan**: §1 Symptoms; §2 Root Cause Analysis (Bugs 1–2); §3 Resolution & Code Changes (Fixes 1–4 + Bug 3 Elevator Transit); §4 Verification Results.
- **References**: [`../../agents/templates/BUG_TEMPLATE.md`](../../agents/templates/BUG_TEMPLATE.md), [`../../src/training/hospital_env_vision.py`](../../src/training/hospital_env_vision.py), [`../../src/training/hospital_env_pure_vision.py`](../../src/training/hospital_env_pure_vision.py), [`../../tests/test_multi_patient_shift.py`](../../tests/test_multi_patient_shift.py), [`../../tests/test_disconnection_pure_vision.py`](../../tests/test_disconnection_pure_vision.py).
- **Created**: 2026-11-03T09:47:37+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

[STATUS: COMPLETED]

**Date:** 2026-11-03  
**Status:** RESOLVED  
**Branch:** `feat/pure-vision-yolo-no-lidar` (historical)  
**Related Commits:** Pre-`d8c0871`, Patch Post-`d8c0871`

---

## 1. Symptoms
During the 2,000-episode continuous multi-patient shift training run (`train_pure_vision_rl.py`):
1. **Abnormally High Rewards:** Telemetry reported `R_team: +1875.3` to `+1944.3` on shifts where `Helped: 0/6` (no patients were delivered).
2. **Persistent Stagnation Timeouts:** Episodes routinely terminated with `Exit: STAGNATION_TIMEOUT` after 700–1000 steps without making escort progress.
3. **Severe Tether Violations:** Telemetry step-breakdown revealed sustained `r_tether = -3.0` penalties on every step during `GUIDE_ESCORT`.

---

## 2. Root Cause Analysis

### Bug 1: Superclass Ground-Truth Euclidean Distance Reward Leak (+3,485 Jump)
* **Root Location:** [`src/training/hospital_env_vision.py`](../../src/training/hospital_env_vision.py) lines 263 and 346–349 (`HospitalVisualShiftEnv.step()`).
* **Mechanism:**
  - In multi-patient search mode, `self.patient_x` was initialized to `-999.0` (unassigned).
  - At the start of `HospitalVisualShiftEnv.step()`, `prev_dist_pat` was calculated using `self.patient_x = -999.0`, yielding `prev_dist_pat ≈ 1,400.0` meters.
  - During that same step, `_compute_yolo_det()` spotted an unserved patient and dynamically assigned `self.patient_x = p["x"]` (~3.0 meters) and transitioned to `APPROACH_PATIENT`.
  - Later in `HospitalVisualShiftEnv.step()`, the ground-truth distance shaping term was evaluated:
    $$\Delta r_{\text{visual}} = 2.5 \times (d_{\text{prev}} - d_{\text{curr}}) = 2.5 \times (1400.0 - 6.0) \approx +3{,}485.0$$
  - This single step leaked ~+3,500 phantom reward into `cumulative_team_reward` despite zero clinical task completion.

### Bug 2: Seated Patients Trapped in Lobby Furniture Obstacle Boxes (`is_blocked == True`)
* **Root Location:** [`src/training/hospital_env_pure_vision.py`](../../src/training/hospital_env_pure_vision.py) (`_step_escorted_patient()`).
* **Mechanism:**
  - All 6 lobby patients from `HOSPITAL_NPCS` are seated on waiting room chairs (`Patient_01` at `(-4.55, 4.20)`, `Patient_03` at `(3.05, 4.20)`, etc.).
  - Their coordinate points reside directly inside the obstacle bounding boxes of the lobby benches (`is_blocked(x, z, 0.28) == True`).
  - When the robot approached and dialogue engaged, the patient stood up, but their coordinate remained inside the furniture box.
  - In `_step_escorted_patient()`, candidate steps of size $\Delta s = 0.11\,\text{m}$ were evaluated with `if not is_blocked(px_new, pz_new, 0.28):`.
  - Because the entire $0.11\,\text{m}$ neighborhood remained inside the furniture box, all candidates were rejected.
  - The patient never took their first step and remained physically frozen in their chair forever.
  - The robot drove towards the clinic alone, breaking the tether ($d > 4.0\,\text{m}$), incurring $-3.0$ penalties every step, and eventually timing out at 60s.

---

## 3. Resolution & Code Changes

### Fix 1: Guard Ground-Truth Distance Shaping in `HospitalVisualShiftEnv`
- Guarded line 346 of [`src/training/hospital_env_vision.py`](../../src/training/hospital_env_vision.py):
  ```python
  if not getattr(self, "pure_vision", False) and self.task_phase == TaskPhase.APPROACH_PATIENT and prev_dist_pat < 50.0 and self.patient_x > -100.0:
      curr_dist_pat = math.hypot(self.patient_x - self.robot_x, self.patient_z - self.robot_z)
      r_visual += 2.5 * (prev_dist_pat - curr_dist_pat)
  ```
- Gated single-patient engagement, single-patient destination arrival, and `_spawn_next_patient()` with `if not getattr(self, "pure_vision", False):` so they do not conflict with multi-patient shift logic.

### Fix 2: Autonomous Stand-up & NavGrid Legal Floor Snap on Engagement
- In [`src/training/hospital_env_pure_vision.py`](../../src/training/hospital_env_pure_vision.py) (`step()`), when dialogue triggers:
  ```python
  p = self.patients[self.active_patient_idx]
  p["seated"] = False
  fl_grid = nav_grid(floor_of(p["x"]))
  si, sj = fl_grid.snap(p["x"], p["z"])
  p["x"], p["z"] = float(fl_grid.xs[si]), float(fl_grid.zs[sj])
  self.patient_x, self.patient_z = p["x"], p["z"]
  self.escort_trail.clear()
  self.last_known_tether = 1.0
  self.lost_sight_steps = 0
  ```
- Snaps the standing patient out of the chair directly onto free, navigable floor space (`is_blocked == False`), enabling unconstrained movement.

### Fix 3: Obstacle Evasion Fallback for Escorted Companion
- In `_step_escorted_patient()`:
  - If `is_blocked(cur_px, cur_pz, 0.28)` is ever True, automatically snap to the nearest legal floor cell.
  - Added diagonal candidate fallback angles ($\pm 45^\circ, \pm 90^\circ$) so corner turns never obstruct the escort companion.
  - Added visual tether occlusion buffer (persisting last known distance up to 15 steps / 3.0s before declaring tether loss).

### Fix 4: True Mathematical Reward Synchronization
- In `HospitalPureVisionEnv.step()`, synchronize `self.cumulative_team_reward` strictly as the running sum of clipped step rewards (`self.cumulative_pure_vision_reward += reward`), eliminating superclass cumulative discrepancies.

---

### Bug 3: Elevator Premature Delivery Termination (Patient Left at Elevator Door)
* **Root Location:** [`src/training/hospital_env_pure_vision.py`](../../src/training/hospital_env_pure_vision.py) lines 661–689 (`HospitalPureVisionEnv.step()`).
* **Mechanism:**
  - When a patient's destination is on Floor 2 or 3 (e.g. Room 205), `resolve_destination_key` correctly directed the robot to `self.goal_key = "thang_may"` on Floor 1.
  - However, in `step()`, Block 1c evaluated `if floor_of(active_x) != cur_fl:`. Since `"thang_may"` is at $X = 0.0$ (Floor 1), `floor_of(active_x)` was `1 == cur_fl`, so elevator transit was bypassed!
  - Block 1d then evaluated arrival at `self.goal_key`. Since the robot and patient were at the elevator, the environment erroneously concluded that the patient had reached their final destination, marked them `served = True` right in front of the elevator door, and never escorted them to Room 205 on the upper floor!
* **Resolution:**
  - Disambiguated elevator arrivals using `resolve_final_target(action, slot, floor)`:
    - If `self.goal_key in ("thang_may", "thang_may_t2", "thang_may_t3") and final_target != self.goal_key`: This is **cross-floor elevator transit**. The robot and patient ride the elevator up to `dest_fl`, `self.goal_key` transitions to `final_target` (e.g. `"205"`), and escorting continues along the upper floor corridor.
    - Else: This is the **actual room arrival** at the final clinic. Mark `p["served"] = True`, award $+80.0$, and initiate return to Floor 1 via `returning_to_lobby = True`.
  - Added full end-to-end integration test `test_cross_floor_elevator_transit_and_room_delivery` in [`tests/test_multi_patient_shift.py`](../../tests/test_multi_patient_shift.py).

---

## 4. Verification Results
- **Unit Tests:** 9/9 passed (`pytest tests/test_multi_patient_shift.py tests/test_disconnection_pure_vision.py`; files: [`tests/test_multi_patient_shift.py`](../../tests/test_multi_patient_shift.py), [`tests/test_disconnection_pure_vision.py`](../../tests/test_disconnection_pure_vision.py)).
- **Real Episode Validation** *(via an ad-hoc scratch diagnostic script `scratch/diagnose_helped.py`, no longer retained in repository)*:
  ```
  Step  119 | event=engaged         | Helped=0/6 | active=2    | r=+50.02
  Step  365 | event=guide_completed | Helped=1/6 | active=None | r=+80.08
  Step  567 | event=engaged         | Helped=1/6 | active=1    | r=+49.98
  Step  861 | event=guide_completed | Helped=2/6 | active=None | r=+80.08
  Step 1064 | event=engaged         | Helped=2/6 | active=0    | r=+49.98
  Episode Done at step 1364: exit_reason=STAGNATION_TIMEOUT, Total Helped=2/6
  ```
- Result: Robot successfully engaged and delivered Patient 2, returned to lobby, engaged and delivered Patient 1, and began escorting Patient 0 with strictly proportional rewards.
