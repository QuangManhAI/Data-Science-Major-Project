# RAW VOICE AUDIT REPORT — Ariadne Voice Cloning Pipeline

**Date:** 2026-11-26 · **Scope:** `data/raw/real_voice/` · **Machine inventory:** `data/processed/voice_cloning/manifests/raw_voice_inventory.csv`

## Scope decision

| Tier | Contents | Decision |
|---|---|---|
| Project recordings | 25 speaker dirs, 1,546 audio files | **ELIGIBLE** — processed |
| `Lê Hà/Open_Datasets/` | External corpora (ViVoice34, VietSuperSpeech…): ~101,706 files / ~9,669 dirs | **DEFERRED** — third-party corpus, not project voice talent; infeasible on CPU (~100k+ files); flagged for separate decision |
| `Phương Uyên/Giọng clone` | 7 synthetic files | **EXCLUDED** — synthetic voice, must not enter real-voice clone set |

## Eligible speaker inventory (25 dirs)

| # | Speaker dir | Files | Notes |
|---|---|---|---|
| 1 | Female 30 | 71 | m4a |
| 2 | Male 30 | 25 | m4a |
| 3-4 | Hoàng Tuấn/{Nam 20,Nữ 20} tuổi | 80 | m4a |
| 5-7 | Phương Uyên/{Nữ 20 tuổi, Trẻ con/Nam 10, Trẻ con/Nữ 10} | 210 | m4a |
| 8-11 | Lê Hà/Nam 20/{A,A2,A3,A4} | 241 | .wav (WebM/Opus) |
| 12 | Lê Hà/Nam 30/M30 | 70 | .wav |
| 13 | Lê Hà/Nam 50/M50 | 10 | .wav |
| 14-19 | Lê Hà/Nữ 20/{B,B1,B2,B3,B7,B8} | 479 | .wav |
| 20-24 | Lê Hà/Nữ 30/F30_01..05 | 350 | .wav |
| 25 | Lê Hà/Nữ 50/F50 | 10 | .wav |

## Findings

- **Format anomaly (pre-existing):** Lê Hà `.wav` files are actually WebM/Opus or AAC. Several batches (**A, M50, B7, B8, F30_02, F30_05, F50**) have **no duration header** → naive ffprobe duration check marks them unreadable; decoded PCM is the ground truth (fixed in pipeline).
- No transcripts exist (unannotated dataset) → OmniVoice auto-ASR (whisper-large-v3-turbo) used for reference transcription at inference time.
- B7 retains duplicate content of deleted B6 (by design, kept as canonical batch).
- No 0-byte/corrupt files among the 1,546 eligible files; all decoded successfully.
