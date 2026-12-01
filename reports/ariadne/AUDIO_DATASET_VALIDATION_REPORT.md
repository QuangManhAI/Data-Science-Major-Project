# Audio Dataset Validation Report — Phase 6A

**Phase:** 6A — audio dataset validation
**Status:** PASS WITH WARNINGS — every probed file decodes, but 63% of rows carry container/metadata issues
**Scope:** all project audio indexed by `audio_inventory.csv` plus a full disk walk for uncovered files; public reference corpora (`Open_Datasets/`), `.venv`, `node_modules`, `.git` excluded from the walk
**Tooling:** `scripts/validate_audio_dataset.py` (new, additive — writes only to `logs/phase6/`). Probes use soundfile/ffprobe/ffmpeg; archive members are decoded from the zip stream and CRC-checked. No source file was modified or converted.

## 1. Method

The validator reads `audio_inventory.csv` (4,469 rows; 3,119 on-disk paths + 1,350
`archive_member` `path.zip::member` virtual paths), probes every row, and cross-checks
three ground-truth sources:

- `src/data/stt/manifests/download_manifest.csv` — md5/size records (1,867 rows)
- `data/annotations.json` — STT ground truth (180 records, 360 expected files)
- disk walk — files on disk missing from the inventory (coverage gaps)

Artifacts (gitignored): `logs/phase6/validation_summary.json`, `validation_rows.csv`,
`validation_issues.csv`, `coverage_rows.csv`, `probe_rows.csv` (probe cache; reruns are fast).

## 2. Headline counts

| Metric | Value |
|---|---|
| Inventory rows inspected | **4,469** (100% probed, 0 unreadable) |
| Valid rows | **1,645** (36.8%) |
| Rows with ≥1 issue | **2,824** (63.2%) |
| Undecodable / corrupt | **0** — every row decoded or CRC-verified |
| Unsupported formats | **0** — all decodable; issues are *mislabelled* containers, not unsupported codecs |
| Audio files on disk (walked) | 3,477 |
| On-disk files absent from inventory | **414** in 23 groups |
| Manifest rows | 1,867 — 3 missing files, 75 md5 mismatches, 6 null paths |
| Annotation expected files | 360 — **all resolved** (0 missing, 0 ambiguous) |

### Issue counts (rows; a row may carry several)

| Issue | Rows | Detail |
|---|---|---|
| `CONTAINER_MISMATCH` | **2,630** | all `.wav`-named files that are really Opus/WebM/M4A — see F1 |
| `DUPLICATE` | **390** | 160 md5 groups; F30 backup-reimport copies dominate — see F3 |
| `DURATION_MISMATCH` | **148** | manifest `duration_seconds` wildly stale — see F2 |
| `CLIPPED` | **24** | 16 unique files, mild clipping — see F4 |
| `MD5_MISMATCH` (row level) | 0 | mismatches exist only at manifest level — see F2 |
| `SILENT` | **0** | no row below −60 dBFS — see F5 |

## 3. Format and sample-rate distribution

| Actual container/codec | Rows |
|---|---|
| Opus (raw + Matroska/WebM) | 2,310 |
| WAV / PCM-16 | 1,451 |
| AAC (M4A/MP4 + raw) | 708 |

| Sample rate | Rows |
|---|---|
| 48,000 Hz | 2,850 |
| 16,000 Hz | 1,610 |
| 44,100 Hz | 6 |
| 24,000 Hz | 3 |
| 22,050 Hz | 0 — **not present** |
| MP3 | 0 files — **not present anywhere** |

The two real rate tiers are **48 kHz** (compressed sources) and **16 kHz** (processed
eval WAVs). WAV bit depth is uniformly PCM-16; compressed rows carry no meaningful
bit depth.

## 4. Findings

### F1 — 2,630 `.wav` files are not WAV (CONTAINER_MISMATCH)

All 2,630 mismatches are files named `*.wav` whose true container is:

| True format (ffprobe) | Rows |
|---|---|
| `?/opus` | 1,190 |
| `matroska,webm / opus` | 1,120 |
| `mov,mp4,m4a,3gp,3g2,mj2 / aac` | 160 |
| `?/aac` | 160 |

Clustered in `data/raw/real_voice` (1,140), `data/raw/archives` (1,140 zip members),
and `data/raw/_backup_f30_reimport_2026-10-30` (350). The speaker-group breakdown is
exactly 80 rows each for `Nam 20` A/A2/A3 and `Nữ 20` B/B1/B2/B3/B7 — these are the
annotated benchmark sessions, downloaded/delivered in compressed containers but
labelled `.wav`.

**Impact:** PhoASR evaluation survives this only because librosa/soundfile sniff magic
bytes, not extensions. Any tool that trusts the extension (or uses a libsndfile build
without AAC/M4A support — the project `.venv` libsndfile cannot decode `.m4a`) fails.
The zip members are the same mislabelled streams (EBML/Matroska magic `\x1aE\xdf\xa3`).

**Severity:** MEDIUM — data is intact and decodable, but the extension lies about the
container on the majority of the dataset.

### F2 — Manifest metadata is stale for the F30 session set

- **75 md5 mismatches** against `download_manifest.csv`: 71 files under
  `data/raw/real_voice/Lê Hà/Nữ 30/` + 4 archives (`F30_02.zip`, `F30_03.zip`,
  `F30_05.zip` under `Nữ 30`, `B3.zip` under `Nữ 20`). The extracted Nữ 30 audio
  no longer matches the recorded download checksums — re-exported or re-downloaded
  after the manifest was written.
- **148 `DURATION_MISMATCH` rows** (142 `.wav`, 6 `.m4a`; 77 raw + 71 archive
  members): recorded `duration_seconds` mean **330 s** (max **23,765 s** ≈ 6.6 h)
  vs decoded mean **4.12 s** (2.6–10.7 s). 134 of 148 are `Lê Hà/Nam 30` (67 raw +
  67 archive members) + `Hoàng Tuấn` 6 + `Lê Hà/Nam 20` 8. The manifest durations
  describe pre-split session audio, not the segmented files on disk.
- **3 missing archives** — in manifest but not on disk:
  `data/raw/archives/Lê Hà/Nữ 20/B (2).zip`,
  `data/raw/archives/Lê Hà/Nữ 20/Bản sao của B.zip`,
  `data/raw/archives/Lê Hà/Nữ 30/F30_06.zip`
- **6 manifest rows** with null `local_relative_path` (unverifiable entries).

**Severity:** MEDIUM — the manifest can no longer be trusted as a provenance record
for the Nữ 30/Nam 30 sessions; downstream tools joining on `duration_seconds` or md5
will silently mis-join.

### F3 — 390 duplicate rows in 160 md5 groups

- Dominated by the F30 reimport: `Lê Hà/Nữ 30/F30_*` files triplicated across
  `data/raw/real_voice`, `data/raw/_backup_f30_reimport_2026-10-30/real_voice/Bản sao của F30`,
  and `.../staging/Nữ 30/Bản sao của F30 (2)`; plus processed/raw wav pairs between
  `src/data/stt/processed/real_voice/wav` and the backup tree.
- 70 of 160 groups span multiple top-level dirs (cross-tree copies, not just siblings).
- **Speaker-integrity flag:** one md5 group crosses speakers —
  `Hoàng Tuấn/Nữ 20 tuổi/Nu_C05.m4a` ≡ `Phương Uyên/Nữ 20 tuổi/B_C05_r.m4a`
  (identical audio filed under two different speakers).

**Severity:** LOW for storage, HIGH for one item — the cross-speaker identical file
must be resolved before either file is used as speaker ground truth.

### F4 — Clipping: 24 rows / 16 unique files

All 16 unique clipped files live under `Lê Hà/Nữ 20/B1/` and appear triplicated
(raw + processed + archive copies), `clip_frac` ≈ 0.001–0.003 — mild, at-segment-edge
clipping, not sustained distortion.

**Severity:** LOW — usable for eval; flag for exclusion if clean reference audio is needed.

### F5 — Signal levels: clean

`rms_dbfs` mean −25.5, min −53.9. **Zero** rows below −60 dBFS (no SILENT flags),
85 rows below −50 dBFS (quiet but audible), zero rows with `silence_frac` > 0.9.
No empty or all-silence recordings in the dataset.

### F6 — Coverage: 414 on-disk audio files are not in the inventory

Top groups by parent dir: `data/processed/voice_cloning/*/cloned_samples` (273 —
cloned outputs never indexed), `data/raw/real_voice/Male 30` (25) and its processed
mirror `src/data/stt/processed/real_voice/wav/Male 30` (25) — a whole speaker session
absent from the inventory, scipy test WAVs inside `.venv-tts` (22 — including the
only **3** unreadable files found, exotic 36/45/53-bit test fixtures), `data/tts_cache`
(19 runtime artifacts), `Lê Hà/Nam 50/M50` and `Lê Hà/Nữ 50/F50` (10 each), plus
small numbers of gradio/vieneu sample assets inside `.venv-tts`.

**Severity:** LOW — the venv and `tts_cache` artifacts are not dataset gaps
(inventory-scope noise); the 45 unmanifested recordings (`Male 30` + `Nam 50`/`Nữ 50`)
and 273 indexed clone outputs are worth inventorying.

## 5. Annotation reconciliation (STT ground truth)

`data/annotations.json` records flat paths (no speaker subdir), so the validator
indexes files by basename and applies the eval script's canonical resolution
(`BENCHMARK_SOURCE_DIRS` in `scripts/evaluate_asr.py`):

- **360 / 360 expected files resolved** — 0 missing, 0 unresolvable.
- 80 basenames have multiple speaker-dir candidates; **all 80 resolve to one of the
  two canonical benchmark dirs** in `BENCHMARK_SOURCE_DIRS` — 50 to
  `Phương Uyên/Nữ 20 tuổi` (40 processed + 10 raw), 30 to `Hoàng Tuấn/Nam 20 tuổi`
  (15 processed + 15 raw) — matching `evaluate_asr.py` behaviour.
- The annotation `speaker` codes (A/B) do not map 1:1 to speaker-dir names —
  directory location, not the code, is the authoritative key (and 55 basenames
  legitimately appear under multiple speakers' dirs).

## 6. Format coverage vs. the Phase-6A checklist

| Required check | Result |
|---|---|
| WAV | ✅ 1,451 PCM-16 files decode; but 2,630 `.wav` names are mislabelled (F1) |
| M4A | ✅ decodable via ffmpeg only — project libsndfile cannot; 160 `.wav`-named files are really AAC/M4A |
| MP3 | ➖ none present in the dataset |
| 16 / 24 / 44.1 / 48 kHz | ✅ all present (16 kHz = 1,610; 48 kHz = 2,850; 44.1 kHz = 6; 24 kHz = 3) |
| 22.05 kHz | ➖ not present |
| Empty/silent | ✅ none found |
| Corrupt | ✅ none — all CRC/decode-clean |
| Transcript availability | ✅ 360/360 annotated files resolve |

## 7. Recommended remediation

| # | Action | Severity |
|---|---|---|
| 1 | Re-encode or rename the 2,630 mislabelled `.wav` files — write normalized copies to a separate dir (never overwrite); fix extensions to the true container | MEDIUM |
| 2 | Regenerate `download_manifest.csv` entries for `Lê Hà/Nữ 30`, `Nam 30` sessions (md5 + duration) and fill the 6 null `local_relative_path` rows | MEDIUM |
| 3 | Locate or restore the 3 missing archives (`B (2).zip`, `Bản sao của B.zip`, `F30_06.zip`) | MEDIUM |
| 4 | Resolve the `Nu_C05.m4a` / `B_C05_r.m4a` cross-speaker identical file — decide the true speaker before either is used as reference audio | HIGH (for that item) |
| 5 | Decide a policy for `_backup_f30_reimport_2026-10-30` (350 rows of known duplicates) — exclude from inventory or document as intentional redundancy | LOW |
| 6 | Exclude `.venv-*` and `data/tts_cache` from inventory scope; index the 45 unmanifested recordings (`Male 30`, `M50`, `F50`) and 273 `voice_cloning` outputs | LOW |
| 7 | Tag the 16 clipped `Nữ 20/B1` files so eval can exclude them when clean references are required | LOW |

## 8. Reproducibility

```bash
.venv/bin/python scripts/validate_audio_dataset.py
# reads audio_inventory.csv, src/data/stt/manifests/download_manifest.csv,
# data/annotations.json; writes logs/phase6/{summary,rows,issues,coverage,probe}
```

Deterministic, read-only on the dataset, ~minutes cold / seconds warm with
`probe_rows.csv` present. Requires `ffprobe`/`ffmpeg` on PATH.
