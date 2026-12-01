# SPEAKER REGISTRY REPORT — Adaptive Voice (Phase 4)

**Date:** 2026-12-03 · **Scope:** `sim_vision/python/tts/speaker_registry.py` + `data/processed/voice_cloning/` (25 leaf profiles)
**Constraint:** strictly additive — registry is read-only over the dataset; nothing below modifies existing entry points.

## 1. What the registry is

`SpeakerRegistry` (`tts/speaker_registry.py`) is a **read-only index** over the OmniVoice
voice-cloning dataset. It recursively scans `config.VOICE_CLONING_DIR`
(default `data/processed/voice_cloning/`) for leaf directories containing `metadata.json`,
loads each leaf's `evaluation.json`, and produces frozen `SpeakerProfile` records.

It never writes to or deletes dataset artefacts — it exists purely to answer
*which cloned speakers exist, are they usable, and which should be the default?*

### Leaf layout it understands

```
data/processed/voice_cloning/<source>/<group>/<leaf>/
├── metadata.json              # speaker_id, age_group, reference_audio{}, model{}, generation{}, status
├── evaluation.json            # wer/cer/sim/rtf fields (currently empty → pending) + mos/intel
├── reference/
│   ├── reference_original.wav
│   └── reference_selected.wav # trimmed, 24 kHz mono, loudnorm —20 LUFS (audio THẬT)
└── cloned_samples/VC_01..05.wav
```

`metadata.json` records the full preprocessing provenance of each reference clip:
`mono_conversion → resample_24k → silence_trim → atrim_10s → loudnorm_-20LUFS`,
`reference_audio.duration_seconds`, and `generation.sentences_{total,successful,failed}`.

## 2. Public API

| API | Behaviour |
|---|---|
| `SpeakerRegistry(root=None)` | `root` defaults to `config.VOICE_CLONING_DIR`; `reload()` rescans on demand |
| `speakers()` | all `SpeakerProfile` records found (sorted) |
| `available()` | subset where `profile.available` is true |
| `flagged()` | profiles that are missing artefacts, `needs_review`, or not `eval_complete` |
| `get(speaker_id)` | exact lookup by full `speaker_id` |
| `resolve(speaker_id)` | `get()` with fallback to `default()` — safe for request-time lookup |
| `default()` | see resolution order below |

### `SpeakerProfile` fields

`speaker_id, display_name, gender, age_group, profile_dir, reference_audio_path,
cloned_samples{}, metadata_path, evaluation_path, status, eval_complete,
quality_pending, needs_review, missing[]`

- `gender` is inferred from `speaker_id`/`age_group` → `"nam" | "nữ" | "trẻ con" | "unknown"`.
- `eval_complete` ⇐ `evaluation.json` `outputs_decode_ok == outputs_expected`.
- `quality_pending` ⇐ MOS/intelligibility still `pending_manual_evaluation` (see §4).
- `needs_review` ⇐ `speaker_id` tail ∈ `QUALITY_REVIEW_SUFFIXES = ("M30", "M50", "F30_03")`.

`profile.available` requires **all of**: `status == "completed"` + `eval_complete`
+ `reference_audio_path` present + ≥1 cloned sample + `missing` empty.

### Default resolution order (`default()`)

1. `config.TTS_DEFAULT_SPEAKER` env var — if set, valid **and** available.
2. First available speaker **not** in `needs_review`, sorted by `speaker_id`.
3. First available speaker (relaxing the review gate).
4. `None` — callers must tolerate a `None` default.

`QUALITY_REVIEW_SUFFIXES` profiles are **never** auto-selected as default; they are
only used when a caller explicitly names them.

## 3. Speaker bank — 25 profiles

All 25 leaf profiles have `status: "completed"`, `eval_complete: true`, and 5 cloned
samples each (`VC_01–05`). `reference/` audio is real recorded speech (not synthetic).
`ref` = `reference_audio.duration_seconds` in `metadata.json`.

| speaker_id | gender | age_group | ref (s) | needs_review |
|---|---|---|---|---|
| Female 30 | nữ | 30 | 4.54 | |
| Hoàng Tuấn_Nam 20 tuổi | nam | 20 | 5.00 | |
| Hoàng Tuấn_Nữ 20 tuổi | nữ | 20 | 3.33 | |
| Lê Hà_Nam 20_A | nam | 20 | 3.22 | |
| Lê Hà_Nam 20_A2 | nam | 20 | 4.30 | |
| Lê Hà_Nam 20_A3 | nam | 20 | 2.92 | |
| Lê Hà_Nam 20_A4 | nam | 20 | 2.29 | |
| Lê Hà_Nam 30_M30 | nam | 30 | 2.41 | ⚑ M30 |
| Lê Hà_Nam 50_M50 | nam | 50 | 3.27 | ⚑ M50 |
| Lê Hà_Nữ 20_B | nữ | 20 | 2.52 | |
| Lê Hà_Nữ 20_B1 | nữ | 20 | 5.13 | |
| Lê Hà_Nữ 20_B2 | nữ | 20 | 3.87 | |
| Lê Hà_Nữ 20_B3 | nữ | 20 | 4.63 | |
| Lê Hà_Nữ 20_B7 | nữ | 20 | 3.66 | |
| Lê Hà_Nữ 20_B8 | nữ | 20 | 3.92 | |
| Lê Hà_Nữ 30_F30_01 | nữ | 30 | 2.99 | |
| Lê Hà_Nữ 30_F30_02 | nữ | 30 | 3.33 | |
| Lê Hà_Nữ 30_F30_03 | nữ | 30 | 4.87 | ⚑ F30_03 |
| Lê Hà_Nữ 30_F30_04 | nữ | 30 | 3.53 | |
| Lê Hà_Nữ 30_F30_05 | nữ | 30 | 3.97 | |
| Lê Hà_Nữ 50_F50 | nữ | 50 | 4.00 | |
| Male 30 | nam | 30 | 2.75 | |
| Phương Uyên_Nữ 20 tuổi | nữ | 20 | 3.95 | |
| Phương Uyên_Trẻ con_Nam 10 | trẻ con | ~10 | 2.40 | |
| Phương Uyên_Trẻ con_Nữ 10 | trẻ con | ~10 | 3.88 | |

### Coverage

| Axis | Count | Detail |
|---|---|---|
| Gender | nam 8 · nữ 15 · trẻ con 2 | gender inferred; `trẻ con` overrides adult buckets |
| Age | ~10: 2 · 20: 13 · 30: 8 · 50: 2 | child voices from Phương Uyên source |
| Source | Lê Hà 17 · Phương Uyên 3 · Hoàng Tuấn 2 · project singles 3 | singles: `Female 30`, `Male 30` |
| Reference duration | 2.29–5.13 s, mean ~3.6 s | 9 profiles below the 3 s guideline (see §5) |

This gives the adaptive-voice layer a real per-(gender × age-band) speaker pool:
20s/30s are dense; 50s is 2 speakers; children are represented (2).

## 4. Evaluation state in leaf `evaluation.json`

Every leaf carries `evaluation.json` whose metric fields (`wer`, `cer`, `sim`, `rtf`)
are **empty**, with `mos`/`intel = pending_manual_evaluation` → `quality_pending = True`
on all 25 profiles.

The **measured** results live in `data/processed/voice_cloning/test/evaluation/*.csv`
(produced by `scripts/voice_cloning/eval_pipeline.py`, log `reports/eval_pipeline.log`)
and are summarised in `data/processed/voice_cloning/reports/VOICE_CLONING_EVALUATION_REPORT.md`
— they were never back-propagated into the leaf `evaluation.json` files. See
`VOICE_CLONING_EVALUATION.md` (this report's companion) for those numbers.

## 5. Quality flags — `needs_review` rationale

`QUALITY_REVIEW_SUFFIXES = ("M30", "M50", "F30_03")` was chosen from an earlier manual
pass. The **measured** eval run independently confirms these are the three weakest
speakers — the flagging is correct and data-backed:

| Flagged speaker | Measured result | Issue |
|---|---|---|
| `Lê Hà_Nam 30_M30` | similarity **0.779** (lowest of 24) | weakest clone; ref only 2.41 s → re-select longer reference |
| `Lê Hà_Nam 50_M50` | WER **0.333** | ASR-vs-transcript drift on unverified transcript |
| `Lê Hà_Nữ 30_F30_03` | WER **0.286** | ASR rendered "số 304" as "số ba câu" — transcription drift |

No other profile falls below the pack on either axis — the suffix list is neither over-
nor under-inclusive.

## 6. Standardised eval audio

The pipeline emits a clean, independently-split eval set (see companion report §6):
`test/ground_truth/<group>/<speaker>/` (held-out real clip) vs
`test/generated_audio/<group>/<speaker>/` (OmniVoice clone of a *different* source
file — no reference leakage). 24/25 speakers are evaluable this way;
`Lê Hà_Nam 20_A4` has only 1 source file → no independent split (see companion report §5).

## 7. VieNeu preset bank (runtime TTS voices)

Separately from the cloned-speaker bank, the runtime `VieneuEngine` draws presets from
`models/Vie-neu-v3-turbo/gguf/voices/manifest.json`: **25 presets** (first 10 starred
`⭐`), `default: minh_quan_pro`. Each entry is `{id, name, label, frames}` where
`label` encodes `Nam/Nữ · Bắc/Trung/Nam · style` and `frames` is the embedding length
(12–98). Region spread: Bắc 15 · Nam 7 · Trung 2 (+`adam` Nam·Nam). These are the voices
a `voice` field in the TTS request actually selects — the cloned-speaker registry is a
*separate, complementary* bank used for OmniVoice zero-shot cloning.

## 8. Integration notes for the adaptive layer

- `user_profile` (Phase 3) can map `age_group`/`gender` onto a registry speaker via
  `registry.resolve()`; always `resolve()` never `get()` so unknown ids fall back to
  `default()`.
- `needs_review` speakers require explicit opt-in — do not auto-map a demographic onto
  M30/M50/F30_03 without a caller naming them.
- `quality_pending` means *MOS not yet human-rated*, not *broken* — safe to use for
  cloning, but don't advertise them as quality-verified.
- Re-running `registry.reload()` is cheap and picks up newly-cloned leaf dirs without a
  restart.
