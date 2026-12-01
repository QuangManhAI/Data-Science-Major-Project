# VOICE CLONING EXECUTION REPORT — OmniVoice Zero-Shot

**Date:** 2026-11-26 · **Model:** `g-group-ai-lab/g-omnivoice` (Qwen3-0.6B + Higgs Audio 2 codec)
**Method:** zero-shot voice cloning — **no weight updates, no fine-tuning**
**Runtime:** `omnivoice 0.2.1` (conda base env, `/opt/homebrew/anaconda3/bin/python3`) · **Device:** CPU, float32 · **Output:** 24kHz mono WAV
**Script:** `scripts/voice_cloning/run_pipeline.py` · **Log:** `reports/voice_cloning/pipeline.log`

## A. Dataset overview

| Metric | Result |
|---|---|
| Age/group dirs discovered (eligible scope) | 13 |
| Speaker dirs discovered | 25 |
| Eligible speakers | 25 |
| Speakers processed | **25** |
| Speakers failed | 0 |
| Speakers pending review | 0 (8 initially pending → resolved by PCM-duration fix) |
| Deferred corpus | `Open_Datasets/` (~101.7k files, external) · `Giọng clone` (7 synthetic — excluded) |

## B. Audio processing

| Metric | Result |
|---|---|
| Source audio inspected | 1,546 |
| References selected | 25 (one per speaker, 2.3–5.1 s selected) |
| Reference preprocessing | mono → 24kHz → silence trim → atrim ≤10s → loudnorm −20 LUFS |
| Denoised | 0 (no aggressive denoise; originals preserved) |
| Rejected speakers | 0 |

## C. Voice generation

| Metric | Result |
|---|---|
| Expected outputs | 125 (25 × 5 sentences) |
| Successful | **125** |
| Failed | 0 |
| Output size | 59 MB total |
| Time | ~125–290 s per speaker on CPU |

All 5 fixed hospital-navigation Vietnamese sentences generated per speaker (`language="vi"`, diacritics preserved). `ref_text` omitted → OmniVoice auto-transcribed references with whisper-large-v3-turbo (downloaded to HF cache on first run).

## D. Quality control

| Check | Result |
|---|---|
| Decode validation (ffprobe dur>0) | 125/125 PASS |
| Missing outputs | 0 |
| Corrupted/zero-byte | 0 |
| metadata.json per speaker | 25/25 |
| Manifest rows (status=ok) | 125/125 |
| Speaker merging | none — one profile per dir, hierarchy mirrored |
| MOS / speaker-similarity | **pending manual evaluation** (no fabricated scores) — see `evaluation.json` |

## E. Exceptions

| Speaker | Issue | Resolution |
|---|---|---|
| A, M50, B7, B8, F30_02, F30_05, F50 (+F30_04 re-scan) | Opus files lack duration header → initially `pending_review` | Fixed filter to use decoded-PCM duration; all recovered and completed |

No unresolved failures.

## F. Output structure

```
data/processed/voice_cloning/
├── <mirrored raw_voice path>/<speaker>/
│   ├── reference/{reference_original.wav, reference_selected.wav}
│   ├── cloned_samples/VC_01.wav … VC_05.wav
│   ├── metadata.json
│   └── evaluation.json
└── manifests/{raw_voice_inventory.csv, voice_cloning_manifest.csv}
```

## G. Known limitations

- Several references are short (2.3–3.3s) — usable but below the 3s ideal floor; consider re-recording for stronger clones.
- CPU inference ~25–60 s/sentence; a GPU run would be ~10× faster for future scaling (e.g., Open_Datasets tier).
- `Open_Datasets` (~9.7k speaker dirs) deferred — needs explicit decision (scope/GPU).
- Similarity/intelligibility metrics require manual listening or an ASR+embedding eval pass (not yet implemented).

## H. Resume / rerun

```bash
/opt/homebrew/anaconda3/bin/python3 scripts/voice_cloning/run_pipeline.py            # full resumable run
/opt/homebrew/anaconda3/bin/python3 scripts/voice_cloning/run_pipeline.py --scan-only # inventory only
```
Resume is automatic: completed `VC_*.wav` rows in `voice_cloning_manifest.csv` are skipped.
