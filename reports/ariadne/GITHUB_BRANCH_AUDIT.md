# GITHUB BRANCH AUDIT — ARIADNE

**Repo:** `github.com/QuangManhAI/Data-Science-Major-Project` (remote `origin`)
**Baseline:** local `quang-manh` @ `483037a` (2026-11-02), backup `backup/quang-manh-483037a` exists
**Second remote `target`:** unrelated repo — excluded from this audit.
**Baseline status:** `quang-manh` == `origin/quang-manh` (fully in sync). Only `483037a` ("docs: rename and publish STT dataset audit report") is unique vs `origin/main`.
**LFS caution:** `.gitattributes` marks `*.wav *.m4a *.aac *.mp3 *.webm *.flac *.ogg *.zip` as LFS — dataset diffs may compare pointer files only.

## 1. Branch Inventory (13 remote branches)

| Branch | Last commit | Author | Delta vs `quang-manh` (files, +/-) | Content summary |
|---|---|---|---|---|
| `main` / `feat/rl-v3-engagement` | 2026-11-16 | Nhu Pham Quang Manh | ~225 files, +473k/-769 | RL V3 engagement: merged RL pipeline, NPC 2D face plates, engagement reward/env, ReID noise/lag drills, obstacle memory, escort behavior |
| `feat/custom-npc` | 2026-11-18 | notworLe | 225 files, +473k/-769 | Same RL V3 + NPC faces, engagement rewards, ReID drills — near-identical to `main` line |
| `feat/audit-rl-engagement` | 2026-11-13 | Bush Lê | 186 files, +341k/-672 | RL audit: verified failure-video evidence (TETHER_BREAK, STAGNATION, REID_MISMATCH), audit runner, Godot dashcam watchdog, OpenCV stitcher, LISTEN watchdog fix, YOLO release-path fix |
| `feat/human-walk-animation` | 2026-11-11 | QuangManhAI | 141 files, +335k/-549 | Escort lines, audio announcements, robot arm, eval logs, ambience/dataset-voice generation scripts, elevator/patient interaction refactors, `sim_vision/python/voice/` (escort_lines, stt_server, sync_voices, add_dataset_voices) |
| `feat/fine-tuning` | 2026-11-12 | notworLe | 126 files, +289k/-546 | ASR eval benchmark (epoch 1), `train_asr_finetune.py`, `eval_asr_comprehensive.py`, Colab finetune notebook, flexible ASR data path, merged human-walk/escort/audio changes |
| `feat/hospital-vision-dataset` | 2026-11-01 | Bush Lê | 201 files, +80k/-2k | YOLO benchmark/report work, YOLO26-Micro, benchmark YAML, dataset merge/dedup, inspection testset generators |
| `feat/pure-vision-yolo-no-lidar` | 2026-11-09 | zombieTDV | 69 files, +9.6k/-379 | Pure-Vision V2 + headless checkpoint comparison, D-075 benchmark |
| `feat/pure-vision-v2-redesign` | 2026-11-09 | QuangManhAI | 68 files, +9.4k/-378 | Pure-Vision V2 env/training, teacher annealing, `--no-yolo` blind navigation, line-of-sight speaking fix, trash-bin unstick |
| `feat/pure-visual-rl` | 2026-11-01 | zombieTDV | 26 files, +3.3k/-139 | Realistic elevator cabin, active-search shaping, 4k-episode GPU training, dialogue mutex fix, GDScript parse fix, elevator/transit/tether fixes |
| `feat/data` | 2026-11-19 | pickapu | small delta | Real-voice datasets (`Lê Hà`, `Hoàng Tuấn`, `Phương Uyên`, `Nữ 10`, `Male 30`, `Female 30`), `_backup_f30_reimport_2026-10-30` staging, `src/data/stt/` manifests/processed/eval/finetuning, audio_inventory.csv, manifest.csv, integration/GitHub-data reports |
| `feat/hospital-env` | 2026-10-22 | zombieTDV | 0 delta | Fully superseded — already an ancestor of `quang-manh` |
| `quang-manh` | 2026-11-02 | Devin | baseline | docs commit; == local |

No remote tags (`git tag -l` empty).

## 2. Relevance to Ariadne Adaptive Voice

**Voice-critical:**
- `feat/data` — raw voice datasets + STT manifests. **Verified:** local `data/raw/real_voice/` is a superset — `Lê Hà` is a nested dataset root (`Nam 20/30/50`, `Nữ 20/30/50`, `Open_Datasets`, ~104K files locally vs 1,178 committed curated files, all untracked via `/data/raw/` gitignore); `Female 30`/`Hoàng Tuấn`/`Male 30`/`Phương Uyên` top-level counts match. `Nữ 10` exists only as generated-audio test artifact under `data/processed/voice_cloning/test/`, not raw data. Integration value = `src/data/stt/` processing code + manifests, not raw audio.
- `feat/human-walk-animation` — `sim_vision/python/voice/` package (escort_lines, stt_server, sync_voices, add_dataset_voices), `tts/pregen.py`, hospital ambience/text generation, `train_asr_finetune.py`, `select_bud500_refs.py`.
- `feat/fine-tuning` — superset of the voice modules above + ASR eval/finetune tooling (eval_asr_comprehensive, eval_asr_testset, Colab notebook).

**Godot/interaction fixes:** `feat/pure-visual-rl` (dialogue mutex, GDScript parse fix — small, targeted); `feat/audit-rl-engagement` (LISTEN watchdog, YOLO release-path fix).

**RL/vision (separate concern, not voice):** `main`/`rl-v3-engagement`, `custom-npc`, `hospital-vision-dataset`, `pure-vision-*` branches — large deltas on navigation/env/training; do not merge wholesale.

**Superseded:** `feat/hospital-env` (zero delta).

## 3. Conflicts & Duplicates

- `feat/custom-npc` ≈ `origin/main` (both ~+473k; NPC/RL engagement). Pick one line — `main` is canonical.
- `feat/pure-vision-yolo-no-lidar` ⊃ `feat/pure-vision-v2-redesign` (same V2 base + headless checkpoint comparison).
- `feat/fine-tuning` ⊃ voice portion of `feat/human-walk-animation` (both modify `sim_vision/python/voice/` and ASR scripts).
- Any merge of RL branches into `quang-manh` will conflict with uncommitted local TTS work in `sim_vision/python/` — isolate via worktree.

## 4. Integration Decision Matrix

| Branch | Decision | Reason |
|---|---|---|
| `feat/data` | **Integrate (verify first)** | Voice datasets; file-level/LFS check vs local `real_voice/` before adopting |
| `feat/fine-tuning` | **Integrate (cherry-pick)** | Most complete ASR eval + voice-module superset |
| `feat/human-walk-animation` | **Superseded by fine-tuning** for voice files; cherry-pick escort_lines/ambience if not in fine-tuning | Overlap |
| `feat/pure-visual-rl` | **Cherry-pick fixes** | dialogue mutex + GDScript parse fix are small and valuable |
| `feat/audit-rl-engagement` | **Cherry-pick fixes** | LISTEN watchdog + YOLO release-path fix; skip audit artifacts |
| `feat/hospital-vision-dataset` | **Defer** | Vision benchmarking; orthogonal to voice work |
| `feat/pure-vision-*` | **Defer** | Navigation pipeline, not voice |
| `main`/`rl-v3-engagement`, `custom-npc` | **Defer** | Large RL deltas; would destabilize baseline |
| `feat/hospital-env` | **Skip** | Already merged |

## 5. Integration Strategy

Create `integration/adaptive-voice` worktree off `quang-manh`, then:
1. Verify `feat/data` file-level equality vs local `data/raw/real_voice/` (LFS-aware); adopt only missing files/manifests.
2. Cherry-pick `feat/fine-tuning` voice/ASR-eval files (not the whole branch merge).
3. Cherry-pick targeted fixes from `pure-visual-rl` and `audit-rl-engagement`.
4. Leave RL/vision branches out; document for later workstream.

No commits/pushes without explicit authorization.
