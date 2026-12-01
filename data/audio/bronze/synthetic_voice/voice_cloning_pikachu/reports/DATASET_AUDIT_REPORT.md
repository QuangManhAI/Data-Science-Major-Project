# DATASET AUDIT REPORT — Voice Cloning Pipeline

**Date:** 2026-11-27 · **Source of truth:** `data/raw/real_voice/` filesystem
**Machine inventory:** `manifests/raw_voice_inventory.csv` (1,546 eligible files + earlier full audit)

## Scope

| Tier | Content | Decision |
|---|---|---|
| Project recordings | 25 speaker dirs, 1,546 files | ELIGIBLE |
| `Lê Hà/Open_Datasets/` | ~101,706 files / ~9,669 dirs (ViVoice34, VietSuperSpeech, VIVOS…) | DEFERRED — external corpus, separate decision needed |
| `Phương Uyên/Giọng clone` | 7 files | EXCLUDED — synthetic |

## Speaker inventory (25)

| Group | Speaker dirs | Files | Format (actual) | metadata.json |
|---|---|---|---|---|
| Female 30 | 1 | 71 | m4a | – |
| Male 30 | 1 | 25 | m4a | – |
| Hoàng Tuấn | 2 | 80 | m4a | – |
| Phương Uyên | 3 | 210 | m4a | – |
| Lê Hà/Nam 20 | 4 (A, A2, A3, A4) | 241 | WebM/Opus `.wav` | ✓ |
| Lê Hà/Nam 30 | 1 (M30) | 70 | WebM/Opus `.wav` | ✓ |
| Lê Hà/Nam 50 | 1 (M50) | 10 | WebM/Opus `.wav` | ✓ |
| Lê Hà/Nữ 20 | 6 (B,B1,B2,B3,B7,B8) | 479 | WebM/Opus `.wav` | ✓ |
| Lê Hà/Nữ 30 | 5 (F30_01–05) | 350 | WebM/Opus `.wav` | ✓ |
| Lê Hà/Nữ 50 | 1 (F50) | 10 | WebM/Opus `.wav` | ✓ |

## Findings

- **Extension mismatch:** all Lê Hà `.wav` are WebM/Opus or AAC — decode via ffmpeg; several batches lack duration headers (ground truth = decoded PCM).
- **Transcripts:** no human-verified transcripts exist. `unannotated/metadata.csv` provides `script_reference` (prompt-code inference, 275 rows) — used as test transcript with corroboration by ASR; remaining samples use `asr_unverified` ASR text (flagged, never treated as verified GT).
- **A4** = incomplete session (1 file only) → cannot form independent Ref/Test split → `NOT_EVALUABLE`.
- **Speaker-identity caveat (pre-existing):** A vs A2 share app subject-id `"A"` but zero content overlap — kept as distinct profiles; merge later if confirmed.
- B7 = retained canonical copy of deleted B6 (duplicate export).
- 0 corrupt/0-byte files among eligible set.
