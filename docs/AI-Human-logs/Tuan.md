# Tuan Decision Log — AI-Assisted Architecture Records

- **Motivation/Background**: Captures architectural, dataset, evaluation, toolchain, and thesis-writing decisions made during AI-assisted development to ensure long-term auditability and prevent unrecorded drift.
- **Purpose**: Maintain a complete, contiguous, attributable provenance log of decisions for the hospital navigation robot project.
- **Overview Pipeline**: Follows the entry structure defined in `agents/templates/DECISION_LOG_TEMPLATE.md` and metadata header rules in `agents/rules/MD_CONVENTION.md`, using a dedicated `T-NNN` sequence so this log stays contiguous without colliding with global `D-NNN` IDs in `Vuong.md` and `Manh.md`.
- **Detailed Plan**: §1 Decision Index Table (`T-001` to `T-054`); §2 Decision Log Entries (one decision per entry); §3 Summary of Contributions & Decision Evaluation.
- **References**: [agents/templates/DECISION_LOG_TEMPLATE.md](../../agents/templates/DECISION_LOG_TEMPLATE.md), [agents/rules/MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md), [docs/AI-Human-logs/Vuong.md](Vuong.md), [docs/AI-Human-logs/Manh.md](Manh.md).
- **Created**: 2026-10-22T11:45:00+07:00
- **Last Updated**: 2026-12-24T17:34:00+07:00

---

[STATUS: ACTIVE]

## 1. Decision Index

| ID | Title | Decided by | Status |
| :--- | :--- | :--- | :---: |
| [T-001](#t-001--create-dedicated-fixcamera-views-branch-for-simulation-viewport-defects) | Create dedicated `fix/camera-views` branch for simulation viewport defects | human | accepted |
| [T-002](#t-002--dynamically-toggle-ceiling-mesh-visibility-on-top_down-camera) | Dynamically toggle ceiling mesh visibility on `TOP_DOWN` camera | agent-proposed, human-approved | superseded by T-005 |
| [T-003](#t-003--recalibrate-lobby-camera-viewpoint-for-expanded-floor-1-hospital) | Recalibrate `LOBBY` camera viewpoint for expanded Floor-1 hospital | agent-proposed, human-approved | accepted |
| [T-004](#t-004--add-automated-camera-mode-and-ceiling-visibility-gut-unit-test) | Add automated camera mode and ceiling visibility GUT unit test | agent-proposed, human-approved | accepted |
| [T-005](#t-005--hide-ceiling-mesh-for-all-spectator-views-to-prevent-follow-white-screen) | Hide ceiling mesh for all spectator views to prevent `FOLLOW` white screen | agent-proposed, human-approved | superseded by T-006 |
| [T-006](#t-006--restore-ceiling-for-followlobby-lower-follow-camera-and-reframe-top_down) | Restore ceiling for `FOLLOW`/`LOBBY`, lower `FOLLOW` camera, and reframe `TOP_DOWN` | agent-proposed, human-approved | accepted |
| [T-007](#t-007--dynamic-see-through-transparency-for-occluding-interior-walls) | Dynamic see-through transparency for occluding interior walls | human-chosen, agent-implemented | accepted |
| [T-008](#t-008--build-8-axis-godot-vision-benchmark-and-forensic-notebooks) | Build 8-axis Godot vision benchmark and forensic notebooks | human | accepted |
| [T-009](#t-009--fix-supine-bed-and-seated-wheelchairchair-npc-poses-before-regenerating) | Fix supine bed and seated wheelchair/chair NPC poses before regenerating | human | accepted |
| [T-010](#t-010--purge-mislabeled-child-case-and-restore-n36-after-accidental-prompt) | Purge mislabeled child case and restore `N3.6` after accidental prompt | human | accepted |
| [T-011](#t-011--publish-13-page-inference-audit-pdf-with-f1recalltprfpr-and-tpfn) | Publish 13-page inference audit PDF with F1/Recall/TPR/FPR and TP/FN | human | accepted |
| [T-012](#t-012--rebuild-visibility-aware-gt-generator-with-multi-raycast-grid) | Rebuild visibility-aware GT generator with multi-raycast grid | agent-proposed, human-approved | accepted |
| [T-013](#t-013--restore-bed-patient-multi-angle-and-wheelchair-cases-to-eval-set) | Restore bed-patient multi-angle and wheelchair cases to eval set | human | accepted |
| [T-014](#t-014--rename-benchmark-branch-to-feathospital-vision-dataset) | Rename benchmark branch to `feat/hospital-vision-dataset` | human | accepted |
| [T-015](#t-015--revert-experimental-hospital-env-lighting-and-shadow-overhaul) | Revert experimental `hospital-env` lighting and shadow overhaul | human | abandoned |
| [T-016](#t-016--focus-vision-pipeline-and-exclude-standed-from-labeling-scope) | Focus vision pipeline and exclude `standed` from labeling scope | human | accepted |
| [T-017](#t-017--standardize-yolo26n-as-baseline-detector-and-retire-yolov8n) | Standardize YOLO26n as baseline detector and retire YOLOv8n | human | accepted |
| [T-018](#t-018--deploy-local-cvat-via-podman-instead-of-cloud-labeling-services) | Deploy local CVAT via Podman instead of cloud labeling services | human | accepted |
| [T-019](#t-019--adopt-iterative-human-in-the-loop-auto-labeling-with-role-split) | Adopt iterative human-in-the-loop auto-labeling with role split | human | accepted |
| [T-020](#t-020--separate-raw-staging-from-verified-datasets-by-domain-folder) | Separate raw staging from verified datasets by domain folder | human | accepted |
| [T-021](#t-021--expand-facility-and-props-taxonomy-to-15-hospital-classes) | Expand facility and props taxonomy to 15 hospital classes | human | accepted |
| [T-022](#t-022--discard-failed-augmentation-dataset-and-re-audit-gt-in-cvat) | Discard failed augmentation dataset and re-audit GT in CVAT | human | accepted |
| [T-023](#t-023--enforce-leak-free-splits-and-enable-copy_paste-augmentation) | Enforce leak-free splits and enable `copy_paste` augmentation | human | accepted |
| [T-024](#t-024--scale-weak-classes-round-1-via-400-targeted-godot-samples-v4) | Scale weak classes round 1 via 400 targeted Godot samples (`v4`) | agent-proposed, human-approved | accepted |
| [T-025](#t-025--scale-wheelchair-round-2-via-250-targeted-godot-samples-v5) | Scale `wheelchair` round 2 via 250 targeted Godot samples (`v5`) | agent-proposed, human-approved | accepted |
| [T-026](#t-026--re-audit-unified-3120-labels-in-cvat-and-sync-split-and-unsplit-dirs) | Re-audit unified 3,120 labels in CVAT and sync split and unsplit dirs | human | accepted |
| [T-027](#t-027--weigh-edge-compute-cost-before-adopting-800-px-inference-resolution) | Weigh edge-compute cost before adopting 800 px inference resolution | human | accepted |
| [T-028](#t-028--build-independent-robot-patrol-test-set-for-test-only-evaluation) | Build independent robot patrol test set for test-only evaluation | human | accepted |
| [T-029](#t-029--deduplicate-active-inspection-scenes-into-final-benchmark-884) | Deduplicate active inspection scenes into final benchmark (`884`) | human | accepted |
| [T-030](#t-030--abandon-yolo26-micro-compression-after-accuracy-regression) | Abandon YOLO26-Micro compression after accuracy regression | human | abandoned |
| [T-031](#t-031--stop-broad-scaling-and-package-v7_boost-bundle-for-teammates--hf) | Stop broad scaling and package `v7_boost` bundle for teammates & HF | agent-proposed, human-approved | accepted |
| [T-032](#t-032--isolate-rl-v3-audit-on-feataudit-rl-engagement-branch) | Isolate RL V3 audit on `feat/audit-rl-engagement` branch | human | accepted |
| [T-033](#t-033--audit-rl-v3-black-box-via-third-person-evidence-videos) | Audit RL V3 black-box via third-person evidence videos | human | accepted |
| [T-034](#t-034--reject-yolov8-fallback-and-pull-production-hf-models-for-audit) | Reject YOLOv8 fallback and pull production HF models for audit | human | accepted |
| [T-035](#t-035--prune-false-positives-and-retain-bug_03-as-sole-verified-rl-defect) | Prune false positives and retain `BUG_03` as sole verified RL defect | human | accepted |
| [T-036](#t-036--save-session_handovermd-at-end-of-rl-audit) | Save `SESSION_HANDOVER.md` at end of RL audit | human | accepted |
| [T-037](#t-037--retire-2d-face-plate-npc-approach-in-favor-of-3d-godot-npcs) | Retire 2D face-plate NPC approach in favor of 3D Godot NPCs | human | accepted |
| [T-038](#t-038--exclude-heavy-local-vision-artifacts-via-gitinfoexclude) | Exclude heavy local vision artifacts via `.git/info/exclude` | agent-proposed, human-approved | accepted |
| [T-039](#t-039--integrate-nhat_sgod-human_m06-3d-digital-twin-with-sim-to-real-eval) | Integrate `Nhat_sgod` (`human_m06`) 3D digital twin with Sim-to-Real eval | human | accepted |
| [T-040](#t-040--integrate-nhat_v2-3d-digital-twin-and-updated-twin-tooling) | Integrate `nhat_v2` 3D digital twin and updated twin tooling | human | accepted |
| [T-041](#t-041--integrate-lac-3d-digital-twin-with-sim-to-real-benchmark-report) | Integrate `lac` 3D digital twin with Sim-to-Real benchmark report | human | accepted |
| [T-042](#t-042--build-leak-free-merged-simreal-v3-dataset-pipeline) | Build leak-free merged Sim+Real `v3` dataset pipeline | human | accepted |
| [T-043](#t-043--implement-4-tier-domain-masked-yolo26-trainer-and-html-dashboard) | Implement 4-tier domain-masked YOLO26 trainer and HTML dashboard | human | accepted |
| [T-044](#t-044--fix-e5-regression-with-2-stage-diff-lr-and-expand-to-20-eval-charts) | Fix E5 regression with 2-stage diff LR and expand to 20 eval charts | agent-proposed, human-approved | accepted |
| [T-045](#t-045--add-e7e8e9-upgrades-domain-pure-mosaic-wise-ft-reranker) | Add E7/E8/E9 upgrades (Domain-Pure Mosaic, WiSE-FT, reranker) | agent-proposed, human-approved | accepted |
| [T-046](#t-046--switch-colab-training-workflow-to-google-colab-cli-with-hf-backup) | Switch Colab training workflow to `google-colab-cli` with HF backup | human | accepted |
| [T-047](#t-047--halt-tuning-on-legacy-data-and-branch-for-v4-gold-rebuild) | Halt tuning on legacy data and branch for v4 gold rebuild | human | accepted |
| [T-048](#t-048--pivot-v4-rebuild-to-focused-real-patient--doctor-with-vlm-consensus) | Pivot v4 rebuild to focused real `patient` + `doctor` with VLM consensus | human | accepted |
| [T-049](#t-049--run-v4-harvesting-and-verification-exclusively-on-colab-gpu) | Run v4 harvesting and verification exclusively on Colab GPU | human | accepted |
| [T-050](#t-050--enforce-7-robot-aligned-quality-gates-and-exhaustive-only-vlm-check) | Enforce 7 robot-aligned quality gates and EXHAUSTIVE-only VLM check | human | accepted |
| [T-051](#t-051--conclude-v4-collection-at-3100-positives-and-publish-to-hf) | Conclude v4 collection at ~3,100 positives and publish to HF | agent-proposed, human-approved | accepted |
| [T-052](#t-052--isolate-chapter-5-latex-revisions-on-dedicated-review-branch) | Isolate Chapter 5 LaTeX revisions on dedicated review branch | human | accepted |
| [T-053](#t-053--add-3-column-abbreviation-glossary-and-standardize-cover-metadata) | Add 3-column abbreviation glossary and standardize cover metadata | human | accepted |
| [T-054](#t-054--remove-appendix-b-replace-exp-02-and-fold-metrics-into-chapter-5) | Remove Appendix B, replace `EXP-02`, and fold metrics into Chapter 5 | human | accepted |

> *Note: Previously logged entries `D-016`–`D-022` were renumbered to `T-001`–`T-007` so this personal log stays contiguous without colliding with global `D-NNN` IDs in `Vuong.md` and `Manh.md`. Entries `T-008`–`T-054` follow a strict one-decision-per-entry format reconstructed across development history and all Git branches (including shared-server work in `T-039`–`T-043`). `Trigger` statements are edited into concise English without local session identifiers.*

---

## 2. Decision Log Entries

### T-001 — Create dedicated `fix/camera-views` branch for simulation viewport defects
- **Status:** accepted
- **When:** 2026-10-22T11:49:19+07:00
- **Decided by:** human
- **Trigger:** Isolate simulation viewport defect fixes on a new branch instead of modifying `feat/hospital-env` directly.
- **Decision:** Branch off from `feat/hospital-env` into `fix/camera-views` to isolate viewport defect fixes before merging back.
- **Why:** Maintains clean branch hygiene and isolates viewport fixes for regression testing.
- **Rejected:** Committing directly onto `feat/hospital-env` without branch isolation.
- **Touches:** `git branches`
- **Evidence:** `fix/camera-views` created and verified clean prior to merging.

### T-002 — Dynamically toggle ceiling mesh visibility on `TOP_DOWN` camera
- **Status:** superseded by T-005
- **When:** 2026-10-22T11:51:32+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Resolve the solid white roof blocking the `TOP_DOWN` hospital overview camera.
- **Decision:** Toggle `ceiling_mesh.visible = (camera_mode != CameraMode.TOP_DOWN)` in `main.gd` while keeping `CeilingCollision` active.
- **Why:** At `Y = 19.5 m`, the opaque ceiling at `Y = 3.3 m` obscured the full 24 m × 18 m interior; toggling visibility preserves physics collision and lighting.
- **Rejected:** Moving top-down camera below the ceiling (`Y < 3.2 m`), which severely restricts FOV.
- **Touches:** `sim_vision/godot/scripts/main.gd`
- **Evidence:** Ceiling hid in `TOP_DOWN` and restored in `FOLLOW`/`LOBBY` (commit `ad49a1b`).

### T-003 — Recalibrate `LOBBY` camera viewpoint for expanded Floor-1 hospital
- **Status:** accepted
- **When:** 2026-10-22T11:51:32+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Fix the `LOBBY` spectator camera view clipped behind new partition walls and props.
- **Decision:** Update `LOBBY` camera from `(-4.8, 2.85, 8.2)` looking at `(0.0, 1.0, 2.0)` to `Vector3(-4.0, 2.7, 7.8)` looking at `Vector3(0.0, 1.2, 5.0)`.
- **Why:** Frames the reception counter, waiting benches, and central hallway without wall or wheelchair clipping.
- **Rejected:** Retaining legacy single-room camera coordinates in the expanded floor plan.
- **Touches:** `sim_vision/godot/scripts/main.gd`
- **Evidence:** GUT test asserts updated `LOBBY` camera position and look target (commit `ad49a1b`).

### T-004 — Add automated camera mode and ceiling visibility GUT unit test
- **Status:** accepted
- **When:** 2026-10-22T11:57:05+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Verify camera fixes completely and guard against regressions across all three viewer modes.
- **Decision:** Add `test_camera_mode_cycles_and_toggles_ceiling` in `sim_vision/godot/tests/test_main.gd` covering all camera cycles and ceiling visibility flags.
- **Why:** Eliminates regression risk via automated assertions rather than manual visual checks alone.
- **Rejected:** Manual inspection only without unit test coverage.
- **Touches:** `sim_vision/godot/tests/test_main.gd`
- **Evidence:** Godot GUT suite passed 142/142 tests (10,920 asserts; commit `adc8fe6`).

### T-005 — Hide ceiling mesh for all spectator views to prevent `FOLLOW` white screen
- **Status:** superseded by T-006
- **When:** 2026-10-22T12:15:00+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Investigate why the `FOLLOW` spectator view still showed a white surface covering the screen.
- **Decision:** Unconditionally set `ceiling_mesh.visible = false` in `_update_viewer_camera()` for all spectator modes (`FOLLOW`, `TOP_DOWN`, `LOBBY`).
- **Why:** The `FOLLOW` camera sat at `Y = 4.2 m` above the `Y = 3.3 m` ceiling, producing an 83.2% white frame.
- **Rejected:** Lowering `FOLLOW` below 3.0 m without ceiling adjustments due to doorway wall-clipping concerns.
- **Touches:** `sim_vision/godot/scripts/main.gd`, `sim_vision/godot/tests/test_main.gd`
- **Evidence:** White pixel ratio dropped from 83.2% to 2.8%–15.0% across 5 seeds; 142/142 GUT tests passed (commit `e4b17d9`).

### T-006 — Restore ceiling for `FOLLOW`/`LOBBY`, lower `FOLLOW` camera, and reframe `TOP_DOWN`
- **Status:** accepted
- **When:** 2026-10-22T13:25:00+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Fix overexposed lighting and missing ceiling in `FOLLOW` view, and bring the `TOP_DOWN` overview closer.
- **Decision:** Restore ceiling visibility for `FOLLOW`/`LOBBY` (hide only in `TOP_DOWN`), lower `FOLLOW` to `Y = 2.0 m` clamped to `Y ∈ [0.8, 2.8]`, and lower `TOP_DOWN` from `19.5 m` to `13.0 m`.
- **Why:** Hiding the ceiling flooded the interior with outdoor sun/sky SDFGI light; placing `FOLLOW` under the ceiling restores indoor lighting fidelity.
- **Rejected:** Keeping the ceiling hidden or adjusting only `TOP_DOWN` height.
- **Touches:** `sim_vision/godot/scripts/main.gd`, `sim_vision/godot/tests/test_main.gd`
- **Evidence:** Godot GUT suite passed 142/142 tests (10,922 asserts; commit `e6aa490`).

### T-007 — Dynamic see-through transparency for occluding interior walls
- **Status:** accepted
- **When:** 2026-10-22T13:48:00+07:00
- **Decided by:** human-chosen, agent-implemented
- **Trigger:** Keep the robot visible whenever an interior wall occludes the spectator camera line of sight (Option 2B).
- **Decision:** Dynamically apply a semi-transparent `material_override` (`alpha = 0.22`) to interior walls intersecting the camera–robot line of sight; restore full opacity when clear or in `TOP_DOWN`.
- **Why:** Provides continuous visual tracking behind partitions without modifying physics collision or jerking the camera position.
- **Rejected:** Option 1 (raycast spring arm pulling the camera closer to the robot).
- **Touches:** `sim_vision/godot/scripts/main.gd`, `sim_vision/godot/tests/test_main.gd`
- **Evidence:** `test_wall_transparency_when_occluded` passed; 143/143 GUT tests passed (10,928 asserts; commit `e6aa490`).

### T-008 — Build 8-axis Godot vision benchmark and forensic notebooks
- **Status:** accepted
- **When:** 2026-10-23T09:28:19+07:00
- **Decided by:** human
- **Trigger:** Evaluate candidate person detectors systematically across diverse occlusion, posture, distance, and lighting cases in Godot.
- **Decision:** Build an 8-axis, 48→84-case hospital vision benchmark (up to 12,000 frames) with Notebooks 01–05 covering 4-model comparisons, failure-mode galleries, and < 70% detection audits.
- **Why:** Single-angle testing hid severe failure modes under partial occlusion, supine beds, and long range.
- **Rejected:** Evaluating models on a small unstratified sample alone.
- **Touches:** `docs/reports/`, `notebooks/`, benchmark generator and CLI scripts
- **Evidence:** Commits `84768db`, `66166e7`, `a15aa66`, `6f8fa57`, `eec1523`, `f3d090d`.

### T-009 — Fix supine bed and seated wheelchair/chair NPC poses before regenerating
- **Status:** accepted
- **When:** 2026-10-23T17:47:31+07:00
- **Decided by:** human
- **Trigger:** Visually review sample frames showing bed patients sinking into pillows and seated NPC legs clipping through chairs before batch regeneration.
- **Decision:** Require 1–2 preview samples to be adjusted and human-approved first, then delete corrupted batches and regenerate bed-patient, wheelchair, and chair-seated subsets.
- **Why:** Prevents wasting compute regenerating thousands of frames with physically broken poses.
- **Rejected:** Regenerating the full dataset blindly without visual sample sign-off.
- **Touches:** `sim_vision/`, dataset generation scripts
- **Evidence:** Regenerated 1,200-frame dataset with fixed clinical poses (commit `ec717aa`).

### T-010 — Purge mislabeled child case and restore `N3.6` after accidental prompt
- **Status:** accepted
- **When:** 2026-10-23T21:03:00+07:00
- **Decided by:** human
- **Trigger:** Remove the mislabeled pediatric scenario containing no child NPC, and immediately halt/restore `N3.6` after catching an erroneous deletion request.
- **Decision:** Purge the invalid child-patient case (`C20`) to finalize 83 clean benchmark cases while verifying and preserving `N3.6` intact.
- **Why:** Keeps benchmark labels accurate while preventing accidental data loss from a mistaken command.
- **Rejected:** Leaving the mislabeled child scenario in aggregate metrics or deleting `N3.6`.
- **Touches:** `sim_vision/`, benchmark reports
- **Evidence:** Clean 83-case benchmark verified (commit `c739e50`).

### T-011 — Publish 13-page inference audit PDF with F1/Recall/TPR/FPR and TP/FN
- **Status:** accepted
- **When:** 2026-10-24T18:09:00+07:00
- **Decided by:** human
- **Trigger:** Produce a complete visual audit showing data counts, F1/Recall/Precision/TPR/FPR metrics, and 20 real inference examples (10 detected, 10 missed).
- **Decision:** Compile an illustrated Markdown report and export it as a 13-page PDF publication with embedded distribution charts, metric tables, and 20 inference illustrations.
- **Why:** Makes model failure patterns transparent and shareable for team review without re-running notebooks.
- **Rejected:** Reporting summary scalar metrics alone without visual TP/FN examples.
- **Touches:** `docs/reports/`
- **Evidence:** Commits `2b1c8bb`, `603a3be`, `39095e3`.

### T-012 — Rebuild visibility-aware GT generator with multi-raycast grid
- **Status:** accepted
- **When:** 2026-10-24T20:18:00+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Eliminate ground-truth bounding boxes drawn on fully occluded people behind walls/props and prune redundant frames.
- **Decision:** Merge the two legacy datasets into a unified generator using a physical multi-raycast visibility grid and frame pruning, producing a clean 576-frame dataset with dual-box GT vs. detection visuals.
- **Why:** Projection-only ground truth mislabeled invisible NPCs behind walls, distorting detection metrics.
- **Rejected:** Retaining projection-only bounding boxes without raycast occlusion filtering.
- **Touches:** `sim_vision/`, `notebooks/`
- **Evidence:** Zero-defect 576-frame benchmark committed (`8751a2f`, `5e812cf`, `da0f275`).

### T-013 — Restore bed-patient multi-angle and wheelchair cases to eval set
- **Status:** accepted
- **When:** 2026-10-24T22:41:00+07:00
- **Decided by:** human
- **Trigger:** Add back missing supine bed-patient (including side/front angles) and wheelchair cases spotted after dataset pruning.
- **Decision:** Re-include multi-angle bed-patient and wheelchair scenarios inside the rebuilt evaluation dataset and update all corresponding audit reports.
- **Why:** Ensures clinically critical non-standing patient postures remain covered in evaluation.
- **Rejected:** Leaving the pruned dataset focused solely on standing/walking NPCs.
- **Touches:** `sim_vision/`, `docs/reports/`
- **Evidence:** Updated dataset and best/weakest visualization report (commit `edcaf96`).

### T-014 — Rename benchmark branch to `feat/hospital-vision-dataset`
- **Status:** accepted
- **When:** 2026-10-25T02:15:00+07:00
- **Decided by:** human
- **Trigger:** Align branch naming with the actual scope (building hospital vision datasets) instead of `feat/vision-eval-benchmark`.
- **Decision:** Replace `feat/vision-eval-benchmark` with `feat/hospital-vision-dataset` on remote and remove obsolete local branches.
- **Why:** Keeps repository branch names descriptive and consistent with ongoing dataset engineering work.
- **Rejected:** Keeping the outdated `feat/vision-eval-benchmark` branch name.
- **Touches:** `git branches`
- **Evidence:** Remote pushed cleanly on `feat/hospital-vision-dataset`; old local branch removed.

### T-015 — Revert experimental `hospital-env` lighting and shadow overhaul
- **Status:** abandoned
- **When:** 2026-10-25T04:15:00+07:00
- **Decided by:** human
- **Trigger:** Visual checks showed experimental lighting/shadow changes degraded scene clarity rather than improving AI training data quality.
- **Decision:** Revert the experimental `hospital-env` branch changes back to the clean upstream baseline and delete the temporary local branch.
- **Why:** Overly stylized shadows/lighting introduced visual artifacts counterproductive for training stability.
- **Rejected:** Keeping the modified lighting/shadow parameters on top of `hospital-env`.
- **Touches:** `git branches`, `sim_vision/godot/`
- **Evidence:** Working tree reset cleanly to upstream baseline; switched back to `feat/hospital-vision-dataset`.

### T-016 — Focus vision pipeline and exclude `standed` from labeling scope
- **Status:** accepted
- **When:** 2026-10-25T05:00:02+07:00
- **Decided by:** human
- **Trigger:** Prioritize vision datasets (excluding STT from the labeling plan) and drop the `standed` class from manual annotation.
- **Decision:** Scope labeling strictly to vision tasks and exclude `standed` from annotation checklists and class mappings.
- **Why:** Focuses manual review effort on actionable classes affecting robot–human interaction.
- **Rejected:** Including STT tasks or `standed` labels inside the vision annotation sprint.
- **Touches:** `data/vision/`, vision planning docs
- **Evidence:** Updated labeling plan and dataset config without `standed`.

### T-017 — Standardize YOLO26n as baseline detector and retire YOLOv8n
- **Status:** accepted
- **When:** 2026-10-25T05:15:33+07:00
- **Decided by:** human
- **Trigger:** Standardize YOLO26n as the baseline object detector and discontinue YOLOv8n from subsequent training iterations.
- **Decision:** Adopt `yolo26n.pt` as the default base architecture across hospital vision training and evaluation pipelines.
- **Why:** Aligns experiments on the newer YOLO26 architecture selected for the project.
- **Rejected:** Continuing training and baseline reporting on `yolov8n.pt`.
- **Touches:** `configs/`, `data/vision/`, vision training scripts
- **Evidence:** Standardized on YOLO26n from commit `90389c1` onward.

### T-018 — Deploy local CVAT via Podman instead of cloud labeling services
- **Status:** accepted
- **When:** 2026-10-25T05:57:00+07:00
- **Decided by:** human
- **Trigger:** Run manual annotation completely offline without creating external cloud accounts.
- **Decision:** Host CVAT locally using `podman-compose` (`localhost:8080`) for all ground-truth review and relabeling cycles.
- **Why:** Preserves full data privacy, zero cloud dependency, and fast local import/export of YOLO annotation packages.
- **Rejected:** Using hosted online CVAT or third-party cloud annotation platforms.
- **Touches:** local annotation infrastructure
- **Evidence:** Local CVAT containers (`cvat_ui`, `cvat_server`, `cvat_db`) operated across multiple review rounds.

### T-019 — Adopt iterative human-in-the-loop auto-labeling with role split
- **Status:** accepted
- **When:** 2026-10-25T07:23:00+07:00
- **Decided by:** human
- **Trigger:** Distinguish `patient` from `doctor` rather than merging into a single `person` class, combining model drafts with manual CVAT edits.
- **Decision:** Follow a draft → CVAT verify → train → re-label loop and split human detections into explicit `patient` and `doctor` roles (Option A).
- **Why:** A hospital guide robot must distinguish patients seeking assistance from staff members.
- **Rejected:** Single-class `person` detection without role separation.
- **Touches:** `data/vision/`, CVAT annotation packages
- **Evidence:** Updated annotations distinguishing `patient` and `doctor` in `hospital_gold_1387_3class`.

### T-020 — Separate raw staging from verified datasets by domain folder
- **Status:** accepted
- **When:** 2026-10-25T07:32:00+07:00
- **Decided by:** human
- **Trigger:** Enforce clean data governance after finding unreviewed raw frames and bed-patient frames mixed into `dataset/`.
- **Decision:** Move unreviewed and non-matching frames (including leaked bed cases) back to `raw/` and isolate verified releases into dedicated folders (`hospital_gold_1387_3class`, `hospital_props_1600_15class`).
- **Why:** Prevents accidental training on unverified frames and keeps dataset lineage auditable.
- **Rejected:** Storing raw, in-review, and verified subsets inside a single flat directory.
- **Touches:** `data/vision/`
- **Evidence:** Separated raw and verified directories (commits `55dbbd3`, `fd3a13c`).

### T-021 — Expand facility and props taxonomy to 15 hospital classes
- **Status:** accepted
- **When:** 2026-10-25T17:33:00+07:00
- **Decided by:** human
- **Trigger:** Include key wayfinding and safety landmarks (reception counter, waste bins, fire extinguisher, sanitizer dispenser) missing from the initial props list.
- **Decision:** Expand the Godot props dataset to 15 classes (1,600 frames) and verify labels manually in CVAT before locking the dataset manifest.
- **Why:** Enables service/wayfinding navigation around real hospital landmarks beyond people alone.
- **Rejected:** Stopping at the smaller initial prop list without key corridor landmarks.
- **Touches:** `data/vision/`, `configs/hospital_props_15class.yaml`
- **Evidence:** Dataset manifest v2.0 human-verified in CVAT (commits `79c92e6`, `52b7ff4`, `0806f83`).

### T-022 — Discard failed augmentation dataset and re-audit GT in CVAT
- **Status:** accepted
- **When:** 2026-10-30T18:51:32+07:00
- **Decided by:** human
- **Trigger:** Remove the failed augmented dataset and consolidate pre-split images for manual ground-truth verification in CVAT.
- **Decision:** Delete the failed augmentation output directory and consolidate `cvat_unified_3120_package` for human GT review in CVAT prior to splitting.
- **Why:** Training on the earlier augmented copy degraded quality; auditing GT before splitting prevents propagating label errors.
- **Rejected:** Re-using the failed augmented dataset without manual verification.
- **Touches:** `data/vision/`, CVAT annotation package
- **Evidence:** CVAT-verified labels exported and re-integrated prior to splitting.

### T-023 — Enforce leak-free splits and enable `copy_paste` augmentation
- **Status:** accepted
- **When:** 2026-10-30T20:21:16+07:00
- **Decided by:** human
- **Trigger:** Guarantee zero data leakage across train/val/test splits and re-enable `copy_paste` augmentation to push mAP higher.
- **Decision:** Split the CVAT-verified dataset with strict leak checks between train, val, and test, and keep `copy_paste` enabled during training.
- **Why:** Prevents inflated validation metrics from leakage while increasing rare-object exposure.
- **Rejected:** Leaving `copy_paste=0.0` disabled after initial baseline planning.
- **Touches:** `configs/hospital_unified_expanded_17class.yaml`, split/training scripts
- **Evidence:** Verified leak-free split pipeline trained with updated CVAT labels.

### T-024 — Scale weak classes round 1 via 400 targeted Godot samples (`v4`)
- **Status:** accepted
- **When:** 2026-10-30T21:40:20+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Boost under-represented classes (`iv_stand`, `stretcher_cart`) with accurate geometry rather than uncurated bulk collection.
- **Decision:** Render 400 targeted close-up frames using Godot headless (Native Godot Bench), verify labels in CVAT, and train YOLO26n `v4`.
- **Why:** Directly targets weak classes with minimal simulation domain gap and precise bounding boxes.
- **Rejected:** Extracting denser frames from unavailable raw videos or uncurated bulk scaling.
- **Touches:** `configs/hospital_unified_expanded_17class.yaml`, `data/vision/`
- **Evidence:** YOLO26n `v4` reached 95.29% mAP@50 (commit `758dcfd`).

### T-025 — Scale `wheelchair` round 2 via 250 targeted Godot samples (`v5`)
- **Status:** accepted
- **When:** 2026-10-31T15:19:00+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Address remaining sub-90% classes (notably `wheelchair`) after the `v4` evaluation.
- **Decision:** Render a second targeted round of 250 Godot frames, review annotations manually in CVAT, and train YOLO26n `v5`.
- **Why:** Closes the remaining recall gap on `wheelchair` while preserving a compact YOLO26n model.
- **Rejected:** Increasing model size beyond nano or accepting sub-90% `wheelchair` accuracy.
- **Touches:** `configs/hospital_unified_expanded_17class.yaml`, `data/vision/`
- **Evidence:** YOLO26n `v5` reached 91.87% on `wheelchair` (commit `55b0310`).

### T-026 — Re-audit unified 3,120 labels in CVAT and sync split and unsplit dirs
- **Status:** accepted
- **When:** 2026-10-31T08:53:00+07:00
- **Decided by:** human
- **Trigger:** Correct newly discovered annotation mistakes inside `cvat_unified_3120_package` before launching the next training cycle.
- **Decision:** Re-export corrected `annotations.xml` from CVAT and overwrite labels in both the unsplit source directory and every derived split subset prior to retraining.
- **Why:** Ensures single-source-of-truth label consistency between raw archives and active train/val/test splits.
- **Rejected:** Patching only the split folders while leaving stale labels in the source folder.
- **Touches:** `data/vision/`, split/training scripts
- **Evidence:** Verified label synchronization across unsplit and split directories prior to retraining.

### T-027 — Weigh edge-compute cost before adopting 800 px inference resolution
- **Status:** accepted
- **When:** 2026-10-31T15:16:00+07:00
- **Decided by:** human
- **Trigger:** Evaluate whether boosting `imgsz=800` gains accuracy at the expense of real-time robot edge latency.
- **Decision:** Pair targeted CVAT-reviewed data augmentation (Plan A) with explicit 640 px vs. 800 px resolution benchmarking rather than raising resolution blindly.
- **Why:** Higher resolution improves small-object recall but increases inference latency on onboard hardware.
- **Rejected:** Increasing training/inference resolution blindly without measuring speed–accuracy trade-offs.
- **Touches:** benchmark configs, training pipeline
- **Evidence:** Subsequent `v7_boost` benchmark reported explicit 800 px milestone (92.63% mAP@50; commit `bd2a274`).

### T-028 — Build independent robot patrol test set for test-only evaluation
- **Status:** accepted
- **When:** 2026-10-31T17:18:00+07:00
- **Decided by:** human
- **Trigger:** Evaluate the detector from actual robot patrol viewpoints inside Godot rather than random slices of the training generator.
- **Decision:** Generate `Hospital_Robot_Patrol_531`, manually verify all boxes in CVAT (2,240 boxes), and reserve it strictly as a held-out test set while assigning legacy sets to train/val.
- **Why:** Eliminates optimistic bias from in-distribution random splits and tests real patrol navigation views.
- **Rejected:** Mixing patrol test frames into train/val splits.
- **Touches:** `data/vision/`, Notebook 15
- **Evidence:** Patrol benchmark updated with CVAT labels (87.19% mAP@50; commits `ef29d93`, `2d0ee88`, `71870f6`).

### T-029 — Deduplicate active inspection scenes into final benchmark (`884`)
- **Status:** accepted
- **When:** 2026-11-01T02:09:00+07:00
- **Decided by:** human
- **Trigger:** Balance item counts in the test set without duplicating scenes already reviewed in the patrol benchmark.
- **Decision:** Keep the verified patrol set intact, filter duplicate scenes out of the new active inspection capture (353 equipment stations), review in CVAT, and merge into `hospital_robot_final_benchmark_884`.
- **Why:** Achieves balanced 17-class coverage with zero duplicated test frames.
- **Rejected:** Merging overlapping scenes un-filtered or discarding the already-verified patrol labels.
- **Touches:** `configs/`, `data/vision/`
- **Evidence:** Commits `56b6698`, `bc27ab5`, `5b21ff6`, `4e52644`.

### T-030 — Abandon YOLO26-Micro compression after accuracy regression
- **Status:** abandoned
- **When:** 2026-11-01T04:27:00+07:00
- **Decided by:** human
- **Trigger:** Observed across-the-board accuracy drop during the ultra-lightweight `YOLO26-Micro` (0.62M params) experiment.
- **Decision:** Abort the extreme compression branch and revert to fine-tuning full `YOLO26n` for maximum reliability (`v7_boost`).
- **Why:** Preserving > 90% detection accuracy outweighed marginal parameter savings over the already compact YOLO26n model.
- **Rejected:** Deploying `YOLO26-Micro` despite degraded recall/mAP across hospital classes.
- **Touches:** `experiments/`, Notebook 16
- **Evidence:** Experiment documented in commit `13c6914`, then superseded by `v7_boost` (commit `bd2a274`).

### T-031 — Stop broad scaling and package `v7_boost` bundle for teammates & HF
- **Status:** accepted
- **When:** 2026-11-01T07:13:00+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Conclude broad dataset scaling, bundle the best weights with class metadata for teammates, and upload to Hugging Face.
- **Decision:** Package `yolo26n_golden_17class_v7_boost` (`.pt`, `.onnx`, `annotations_metadata.json`, `classes.txt`, `classes_17.json`, `data.yaml`, `README.md`) inside gitignored `release_models/`, upload to Hugging Face, and remove temporary export caches.
- **Why:** Gives teammates drop-in class mappings and deployment binaries without bloating the Git repository.
- **Rejected:** Sharing raw `.pt` weights without metadata or committing large binaries to Git.
- **Touches:** `.gitignore` (`release_models/`), Notebook 16
- **Evidence:** `v7_boost` reached 92.63% mAP@50 @ 800 px (commits `bd2a274`, `b774fde`, `a377cd0`); ~600 MB temp files cleaned.

### T-032 — Isolate RL V3 audit on `feat/audit-rl-engagement` branch
- **Status:** accepted
- **When:** 2026-11-13T10:51:37+07:00
- **Decided by:** human
- **Trigger:** Keep RL auditing tools and evidence scripts isolated from `main`.
- **Decision:** Branch `feat/audit-rl-engagement` directly off `main` for all RL V3 fault-finding scripts and evidence captures.
- **Why:** Prevents temporary audit tooling from affecting production simulation code on `main`.
- **Rejected:** Running audit changes directly on `main`.
- **Touches:** `git branches` (`feat/audit-rl-engagement`)
- **Evidence:** Branch created and pushed with dedicated audit commits.

### T-033 — Audit RL V3 black-box via third-person evidence videos
- **Status:** accepted
- **When:** 2026-11-13T10:59:03+07:00
- **Decided by:** human
- **Trigger:** Require continuous third-person 3D evidence videos (≥ 30 s per scenario) with HUD telemetry without altering robot control logic.
- **Decision:** Add a rolling dashcam watchdog, OpenCV video stitcher, and automated audit runner to record full episodes while keeping robot control code unmodified.
- **Why:** Video evidence makes navigation, tether, and re-ID defects visually indisputable without distorting the system under test.
- **Rejected:** Static screenshots alone or modifying robot logic to trigger forced failures.
- **Touches:** `sim_vision/reports/audit_evidence/`, audit runner and video stitcher scripts
- **Evidence:** Multi-scenario ~35–39 s videos recorded (commits `7ddbe26`, `2555c85`, `3ee474a`, `fd9512f`).

### T-034 — Reject YOLOv8 fallback and pull production HF models for audit
- **Status:** accepted
- **When:** 2026-11-13T19:16:00+07:00
- **Decided by:** human
- **Trigger:** Caught audit running with a fallback YOLOv8 detector and missing voice models instead of the team's actual Hugging Face stack.
- **Decision:** Download the team's real voice and RL checkpoints from Hugging Face and re-run the audit on the actual production stack.
- **Why:** Auditing fallback weights invalidates findings and produces misleading failure modes.
- **Rejected:** Continuing defect analysis on mismatched YOLOv8 fallback weights.
- **Touches:** audit environment setup, detector/voice model paths
- **Evidence:** Re-run completed using project HF checkpoints.

### T-035 — Prune false positives and retain `BUG_03` as sole verified RL defect
- **Status:** accepted
- **When:** 2026-11-14T12:29:52+07:00
- **Decided by:** human
- **Trigger:** Cross-check all flagged RL audit failures and remove non-bugs so only reproducible defects remain documented.
- **Decision:** Archive benign/false-positive captures and keep only `BUG_03_PATIENT_COLLISION_DEADLOCK` (stalling against a stationary patient with LiDAR at 0.25 m) in the official report and bug tracker.
- **Why:** Eliminates noise in defect tracking and focuses fixes on the verified deadlock.
- **Rejected:** Keeping benign wait/stagnation recordings labeled as confirmed bugs.
- **Touches:** `sim_vision/reports/audit_evidence/AUDIT_REPORT.md`, `docs/bugs/BUG_03_PATIENT_COLLISION_DEADLOCK.md`
- **Evidence:** Confirmed deadlock retained in `episode_4_deadlock.log` and corresponding video capture.

### T-036 — Save `SESSION_HANDOVER.md` at end of RL audit
- **Status:** accepted
- **When:** 2026-11-13T22:37:00+07:00
- **Decided by:** human
- **Trigger:** Preserve exact context of RL audit runs, artifacts, and open issues before switching working contexts.
- **Decision:** Write a structured `SESSION_HANDOVER.md` summarizing completed audit runs, evidence paths, and next steps.
- **Why:** Prevents losing verified findings across multi-day audit work.
- **Rejected:** Leaving audit state implicit across terminal logs only.
- **Touches:** `SESSION_HANDOVER.md`
- **Evidence:** File generated and retained in repository root.

### T-037 — Retire 2D face-plate NPC approach in favor of 3D Godot NPCs
- **Status:** accepted
- **When:** 2026-12-05T02:21:32+07:00
- **Decided by:** human
- **Trigger:** Confirm active NPC direction by moving off `feat/custom-npc` 2D face-plate experiments onto the 3D Godot NPC branch (`antigravity`).
- **Decision:** Standardize ongoing NPC development on full 3D assets in Godot on `antigravity` rather than 2D shirt face-plates.
- **Why:** Aligns work with the project's primary 3D digital-twin pipeline and avoids maintaining a superseded 2D prototype.
- **Rejected:** Continuing 2D front/back face-plate textures (`feat/custom-npc`).
- **Touches:** `git branches` (`antigravity`)
- **Evidence:** Active branch switched and verified on `antigravity`.

### T-038 — Exclude heavy local vision artifacts via `.git/info/exclude`
- **Status:** accepted
- **When:** 2026-12-05T02:26:55+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Clean tens of thousands of untracked dataset/output files from Git status without dirtying the shared repository `.gitignore`.
- **Decision:** Add `/data/vision/`, `/runs/`, and `/release_models/` to local `.git/info/exclude`.
- **Why:** Restores responsive Source Control and prevents accidental staging of generated artifacts.
- **Rejected:** Committing local-only exclusions or staging generated dataset/model directories.
- **Touches:** `.git/info/exclude` (local, untracked)
- **Evidence:** `git status -s -uall` dropped from 74,149 untracked files to 122; 0 tracked files modified.

### T-039 — Integrate `Nhat_sgod` (`human_m06`) 3D digital twin with Sim-to-Real eval
- **Status:** accepted
- **When:** 2026-12-10T12:00:00+07:00
- **Decided by:** human
- **Trigger:** Bring the first server-rendered 3D scanned patient twin (`Nhat_sgod`) into the hospital lobby with benchmark validation.
- **Decision:** Integrate `Nhat_sgod` (`human_m06`) on `feat/npc-nhat-sgod`, record Sim-to-Real benchmark artifacts, and merge into `antigravity`.
- **Why:** Establishes an isolated, benchmarked 3D twin integration workflow before scaling to additional NPCs.
- **Rejected:** Adding unbenchmarked 3D assets directly into `antigravity`.
- **Touches:** `sim_vision/`, `feat/npc-nhat-sgod`
- **Evidence:** Merged commits `7550cff`, `ea445b5`, `9b0a874`.

### T-040 — Integrate `nhat_v2` 3D digital twin and updated twin tooling
- **Status:** accepted
- **When:** 2026-12-11T09:00:00+07:00
- **Decided by:** human
- **Trigger:** Upgrade the scanned `nhat` digital twin (`nhat_v2`) and standardize twin benchmarking scripts on the shared server.
- **Decision:** Add `nhat_v2` Sim-to-Real benchmark report and twin tooling on `feat/render-npc-nhat`, then merge into `antigravity`.
- **Why:** Improves digital-twin fidelity and keeps rendering/benchmark scripts reusable for future NPCs.
- **Rejected:** Overwriting `Nhat_sgod` without isolated branch verification.
- **Touches:** `sim_vision/`, `feat/render-npc-nhat`
- **Evidence:** Merged commits `280ab8a`, `bf74709`.

### T-041 — Integrate `lac` 3D digital twin with Sim-to-Real benchmark report
- **Status:** accepted
- **When:** 2026-12-11T15:00:00+07:00
- **Decided by:** human
- **Trigger:** Expand patient diversity in the Godot hospital by validating and merging the `lac` 3D digital twin.
- **Decision:** Publish `lac` Sim-to-Real benchmark report and artifacts on `feat/render-npc-lac`, then merge into `antigravity`.
- **Why:** Broadens appearance diversity for downstream detection and re-identification evaluation.
- **Rejected:** Evaluating robot perception on a single repeated NPC template.
- **Touches:** `sim_vision/`, `feat/render-npc-lac`
- **Evidence:** Merged commits `bdb50c3`, `63365ea`.

### T-042 — Build leak-free merged Sim+Real `v3` dataset pipeline
- **Status:** accepted
- **When:** 2026-12-13T10:00:00+07:00
- **Decided by:** human
- **Trigger:** Combine Sim and Real hospital datasets cleanly while fixing upstream label defects and preventing split leakage.
- **Decision:** Build the leak-free Sim+Real `v3` merged dataset pipeline and unified clean configs on the shared server.
- **Why:** Establishes a single auditable dataset baseline before running multi-stage YOLO26 experiments.
- **Rejected:** Naive dataset concatenation without deduplication or label-defect fixes.
- **Touches:** `configs/`, dataset pipeline scripts
- **Evidence:** Commits `f3f7597`, `a88d18a`.

### T-043 — Implement 4-tier domain-masked YOLO26 trainer and HTML dashboard
- **Status:** accepted
- **When:** 2026-12-13T12:00:00+07:00
- **Decided by:** human
- **Trigger:** Train cleanly across Sim/Real subsets with partial annotations and deliver portable visual benchmark reports.
- **Decision:** Implement a 4-tier domain-masked YOLO26 trainer with COCO semantic init and val-only early stopping, plus an embedded-base64 HTML dashboard.
- **Why:** Prevents unannotated real-world classes from being penalized as false background and keeps reports self-contained.
- **Rejected:** Standard unmasked YOLO loss across mixed domains or external un-embedded plot links.
- **Touches:** `scripts/train/`, `scripts/eval/`, `experiments/results/`
- **Evidence:** Commits `686cf5b`, `0b91a2d`, `1f17538`, `6ad0744`, `9fa416e`.

### T-044 — Fix E5 regression with 2-stage diff LR and expand to 20 eval charts
- **Status:** accepted
- **When:** 2026-12-13T22:22:05+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Diagnose why the initial `v3` Colab run (E5) underperformed E4 and expand diagnostic plots for deeper error analysis.
- **Decision:** Apply 2-stage differential LR to protect the pretrained COCO backbone, fix val per-class `mAP50-95` indexing via `box.ap[pos]`, and expand reporting to 20 charts.
- **Why:** Aggressive fine-tuning degraded pretrained features, and limited charts obscured per-class failure modes.
- **Rejected:** Retaining the single-stage E5 schedule and minimal chart suite.
- **Touches:** `scripts/train/finetune_hospital_merged.py`, `scripts/eval/generate_v3_report_and_viz.py`
- **Evidence:** Commits `4c6b536`, `9c42f83`.

### T-045 — Add E7/E8/E9 upgrades (Domain-Pure Mosaic, WiSE-FT, reranker)
- **Status:** accepted
- **When:** 2026-12-14T09:32:51+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Push Sim+Real accuracy further before deciding whether data quality was the true ceiling.
- **Decision:** Implement Domain-Pure Mosaic, `pub_cls_weight`, val EMA, per-class calibration (E7), layer-wise WiSE-FT with frozen SigLIP/DINOv2 reranker (Phase 1), and E8/E9 distillation hooks.
- **Why:** Tests principled model- and loss-level improvements systematically before pivoting to data rebuilding.
- **Rejected:** Running ad-hoc hyperparameter tweaks without isolated tracking.
- **Touches:** `scripts/train/`, `scripts/eval/`
- **Evidence:** Commits `0d08be6`, `1f334e6`, `0f3ce0c`.

### T-046 — Switch Colab training workflow to `google-colab-cli` with HF backup
- **Status:** accepted
- **When:** 2026-12-14T08:28:23+07:00
- **Decided by:** human
- **Trigger:** Replace manual VS Code Colab Extension runs with `google-colab-cli` and stream checkpoints/telemetry to a private Hugging Face repository.
- **Decision:** Remove broken Drive-mount steps, run `google-colab-cli` from an isolated environment outside `.venv`, and mirror best weights plus telemetry to Hugging Face to survive runtime disconnects.
- **Why:** Drive mounting failed inside the VS Code Colab Extension (`[dfs_ephemeral]`), and CLI control prevents orphaned GPU sessions.
- **Rejected:** Continuing interactive notebook runs with fragile Google Drive mounts.
- **Touches:** Colab training workflow, backup configuration (`607132c`, `a1aabeb`, `8caf6f6`)
- **Evidence:** Confirmed clean remote session lifecycle (`0` active sessions after training completes).

### T-047 — Halt tuning on legacy data and branch for v4 gold rebuild
- **Status:** accepted
- **When:** 2026-12-14T12:32:48+07:00
- **Decided by:** human
- **Trigger:** Stop hyperparameter tuning on legacy datasets due to upstream label quality limits ("garbage in, garbage out") and rebuild v4 cleanly.
- **Decision:** Branch into `feat/dataset-v4-gold-rebuild`, audit external hospital datasets, implement strict quality gates, and expand the held-out test set well beyond 250 images.
- **Why:** Model-side tweaks (`E6`/`E7`) plateaued under noisy ground-truth annotations; fixing data quality yields higher leverage.
- **Rejected:** Continuing to tune YOLO26n/YOLO26s on noisy legacy v3 data alone.
- **Touches:** `scripts/data_pipeline/`, `git branches` (`feat/dataset-v4-gold-rebuild`)
- **Evidence:** Dedicated v4 rebuild branch created (`fa833d6`).

### T-048 — Pivot v4 rebuild to focused real `patient` + `doctor` with VLM consensus
- **Status:** accepted
- **When:** 2026-12-15T01:23:00+07:00
- **Decided by:** human
- **Trigger:** Prioritize building a high-volume real-world `patient` + `doctor` dataset after observing low real positive counts in the broad 17-class harvest.
- **Decision:** Focus the harvester on real hospital `patient` and `doctor` imagery annotated via `YOLO26x + SigLIP + Qwen2.5-VL-7B` Set-of-Mark consensus (auto 4-bit NF4 on < 20 GB GPUs) into 4 reviewable folders.
- **Why:** Real-world human role detection is the primary bottleneck for Sim-to-Real robot performance.
- **Rejected:** Spreading harvesting capacity thinly across all 17 classes with too few real positives.
- **Touches:** `scripts/data_pipeline/`
- **Evidence:** Commits `9b34126`, `d8071cf`, `dcc248f`.

### T-049 — Run v4 harvesting and verification exclusively on Colab GPU
- **Status:** accepted
- **When:** 2026-12-15T06:07:00+07:00
- **Decided by:** human
- **Trigger:** Keep all large-scale scraping, image caching, and VLM verification off the local machine.
- **Decision:** Execute the entire v4 harvesting and Qwen2.5-VL verification pipeline remotely on Colab GPU, mirroring live checkpoints to Hugging Face every 300 images.
- **Why:** Protects local storage/compute and prevents losing long verification progress on disconnects.
- **Rejected:** Running heavy dataset harvesting and VLM inference locally.
- **Touches:** `scripts/data_pipeline/`, Colab execution scripts
- **Evidence:** Commits `be71376`, `ad6912f`, `c2d0e84`.

### T-050 — Enforce 7 robot-aligned quality gates and EXHAUSTIVE-only VLM check
- **Status:** accepted
- **When:** 2026-12-15T05:18:00+07:00
- **Decided by:** human
- **Trigger:** Tighten filtering before scaling after catching talking-head, sitcom, vintage, text-overlay, pillarbox, and nested-box noise in candidate images.
- **Decision:** Enforce 7 robot-aligned quality gates (v2.3.1) including SigLIP hard veto, fail-closed JSON parsing, landscape-only YouTube filter, banned title words, and EXHAUSTIVE-only Qwen2.5-VL acceptance, paired with a group-first atomic split allocator.
- **Why:** Eliminates false labels and video leakage at ingestion time rather than downstream during training.
- **Rejected:** Scaling un-filtered web/video frames with permissive partial-label acceptance.
- **Touches:** `scripts/data_pipeline/robot_pd_gates.py`, `tests/test_v4_real_pd_pipeline.py`
- **Evidence:** Commits `155b394`–`1f4c078`; `pytest tests/test_v4_real_pd_pipeline.py` passed (4/4) with 0% video leakage.

### T-051 — Conclude v4 collection at ~3,100 positives and publish to HF
- **Status:** accepted
- **When:** 2026-12-15T20:45:00+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Avoid excessive Colab runtime once filtered real positives reached ~3,100 images plus 832 hard negatives.
- **Decision:** Conclude v4 harvesting (Option 1), generate a detailed dataset card/README documenting sources and filtering gates, and publish the clean dataset to Hugging Face while cleaning local temp directories.
- **Why:** Balances dataset volume against GPU budget and unblocks downstream training (`T2b` and `M2`).
- **Rejected:** Spinning up extra parallel Colab sessions to chase 6,000+ raw positives at diminishing return.
- **Touches:** Hugging Face dataset release, local cleanup
- **Evidence:** Dataset published; local review temps removed; `colab sessions` clean at 0 active sessions.

### T-052 — Isolate Chapter 5 LaTeX revisions on dedicated review branch
- **Status:** accepted
- **When:** 2026-12-16T19:46:24+07:00
- **Decided by:** human
- **Trigger:** Create a separate branch to audit, correct, and preview Chapter 5 (Computer Vision & Patient Re-ID) before applying verified changes to `antigravity`.
- **Decision:** Perform Chapter 5 LaTeX fixes on `docs/fix-chapter5-vision` with standalone preview PDF and concise changelog README, then apply only verified final report files onto `antigravity`.
- **Why:** Keeps temporary review artifacts isolated while enabling clean teammate inspection.
- **Rejected:** Editing directly on `antigravity` without an isolated preview branch.
- **Touches:** `latex/chapters/05_vision.tex`, `latex/chapters/A_nguon_so_lieu.tex`, `scripts/vision_report_figures.py`
- **Evidence:** Commits `ae940c7`–`79916f1` on `docs/fix-chapter5-vision`; synced cleanly to `antigravity` (`6f7796e`–`4f5596e`).

### T-053 — Add 3-column abbreviation glossary and standardize cover metadata
- **Status:** accepted
- **When:** 2026-12-23T14:32:46+07:00
- **Decided by:** human
- **Trigger:** Standardize technical terminology across the thesis and format cover metadata cleanly for submission.
- **Decision:** Add 3-column glossary (`latex/chapters/00_viet_tat.tex`), retain clear English ML terms where helpful, add course code `012012710702`, and format members as `MSSV - Name` without brackets.
- **Why:** Improves readability and presentation polish across the compiled PDF.
- **Rejected:** Repeating verbose English glosses inside every chapter or using `&`/brackets on the cover.
- **Touches:** `latex/chapters/00_viet_tat.tex`, `latex/cover.tex`, `latex/chapters/05_vision.tex`
- **Evidence:** Commits `5cb7420`, `6fce19d`, `f12bc42`.

### T-054 — Remove Appendix B, replace `EXP-02`, and fold metrics into Chapter 5
- **Status:** accepted
- **When:** 2026-12-23T18:36:35+07:00
- **Decided by:** human
- **Trigger:** Eliminate the vision-only Appendix B and internal `EXP-02` code names so the main report reads concisely and academically.
- **Decision:** Delete `latex/chapters/B_kiem_toan_vision.tex`, fold essential summary metrics into a tighter Chapter 5, and replace `EXP-02` with academic phrasing.
- **Why:** An audit-heavy appendix solely for Chapter 5 diluted the narrative; source traceability remains in Appendix A.
- **Rejected:** Retaining the standalone Appendix B and internal `EXP-02` identifier throughout the submission.
- **Touches:** `latex/chapters/05_vision.tex`, `latex/chapters/B_kiem_toan_vision.tex` (removed), `latex/main.tex`
- **Evidence:** Commits `c702569`, `7897087`, `fab745e`; `latex/main.pdf` rebuilt cleanly.

---

## 3. Summary of Contributions & Decision Evaluation

### 3.1 Overall Contribution Scope (2026-10-22 to 2026-12-23)

Across **151 unique commits** spanning multiple feature branches (including **21 commits** authored on the shared GPU server) and **54 recorded decisions** (one decision per entry):

| Workstream | Decisions | Key Deliverables |
| :--- | :--- | :--- |
| **1. Godot Simulation UX & QA** | `T-001`–`T-007`, `T-015` | Fixed `FOLLOW`/`TOP_DOWN`/`LOBBY` camera framing, indoor ceiling/lighting balance, dynamic wall transparency (Option 2B), GUT camera tests (143/143 passing), and cleanly reverted noisy lighting experiments. |
| **2. Vision Benchmarks & Dataset Engineering** | `T-008`–`T-014`, `T-016`–`T-031` | Built 83-case 8-axis benchmark & 13-page audit PDF; deployed raycast visibility-aware GT; standardized on YOLO26n; ran local Podman CVAT reviews across multiple rounds; separated raw vs. verified domains & expanded to 15 props classes; built independent `hospital_robot_final_benchmark_884`; rejected YOLO26-Micro compression; packaged `v7_boost` (92.63% mAP@50 @ 800 px). |
| **3. RL V3 Black-Box Audit** | `T-032`–`T-036` | Built rolling dashcam watchdog + OpenCV stitcher for ≥ 30 s third-person video evidence on `feat/audit-rl-engagement`; caught & fixed fallback detector mismatch; pruned false positives to `BUG_03_PATIENT_COLLISION_DEADLOCK`; wrote `SESSION_HANDOVER.md`. |
| **4. 3D Digital Twins, Sim+Real v3 & Real v4** | `T-037`–`T-051` | Retired 2D face-plate NPCs; integrated `nhat_sgod`, `nhat_v2`, `lac` digital twins; built leak-free Sim+Real v3 domain-masked trainer & HTML dashboard; switched Colab to `google-colab-cli` with HF backup; halted legacy tuning to rebuild real `patient`+`doctor` v4 on Colab GPU using `YOLO26x + SigLIP + Qwen2.5-VL-7B` + 7 quality gates (0% video leakage, ~3,100 positives + 832 HN). |
| **5. Final Thesis Report (Chapter 5 & Polish)** | `T-052`–`T-054` | Audited Chapter 5 against source code and all active branches on an isolated review branch; added 3-column abbreviation glossary (`00_viet_tat.tex`); removed vision-only Appendix B & internal `EXP-02` codes; standardized cover metadata (`012012710702`, `MSSV - Name`). |

### 3.2 Evaluation of Key Decisions

- **Strongest engineering instincts:**
  - **Visual verification before scaling (`T-009`, `T-013`, `T-026`):** Inspecting sample renders before regenerating thousands of frames and re-auditing CVAT labels caught broken poses, missing bed angles, and mislabeled classes early.
  - **Data-first & leak-free discipline (`T-012`, `T-020`, `T-023`, `T-028`, `T-029`, `T-047`, `T-050`):** Raycast occlusion filtering, strict train/val/test separation, independent patrol testing, stopping legacy v3 tuning to rebuild v4, and enforcing 7 quality gates with atomic group splitting consistently attacked root causes instead of overfitting metrics.
  - **Pragmatic dead-end termination (`T-015`, `T-030`, `T-037`, `T-051`):** Quickly reverting degraded lighting, abandoning `YOLO26-Micro`, retiring 2D NPC plates, and capping v4 harvesting at ~3,100 clean positives saved significant compute and calendar time.
  - **Audit & report rigor (`T-032`–`T-034`, `T-052`–`T-054`):** Refusing to audit fallback weights, relying on unmodified black-box videos, and stripping internal jargon/Appendix B for thesis submission produced credible, reviewer-ready artifacts.
- **Constructive lessons learned:**
  - Earlier iterations (`T-002`→`T-006`, failed augmentation in `T-022`, E5 single-stage LR in `T-044`) required backtracking — keeping those dead ends logged prevents repeating them.
  - Running `E6`/`E7` tuning on v3 before pivoting to `v4` (`T-047`) spent extra GPU budget on a data-limited ceiling.
  - Using two separate Git author configs (local machine vs. shared server) split commit attribution slightly; unifying `user.name` will streamline future provenance tracking.
