# Ariadne Hybrid TTS — Performance & Resource Report

Branch `quang-manh` — Phase 4 measurements. Target environment: Apple Silicon Mac, 16 GB RAM, co-resident with Godot 4.7.2, YOLOv8n and PhoASR/Whisper.

All numbers measured on this machine with the real OmniVoice model (`g-group-ai-lab/g-omnivoice`, CPU `device_map="cpu"`) unless marked `fake`. Static-path measurements are exact; dynamic-path figures are single-run observations, ± a few seconds run to run.

## Summary of measurements

| # | Metric | Result |
|---|---|---|
| 1 | RAM before model load | base interpreter footprint only — model loads lazily on first request, not at server start |
| 2 | Peak RSS during/after load + inference | **~6.5 GB** |
| 3 | CPU utilisation during inference | CPU-bound (torch CPU inference); not separately instrumented — see note |
| 4 | Dynamic synthesis latency (warm) | **18–22 s** per request (RTF ≈ 4.4–6.5× vs audio duration) |
| 5 | Static route decision | **0.1 ms**; WAV streamed from disk (no RAM caching) |
| 6 | Model init + first synthesis | **37.8 s** (weights load + Whisper auto-ASR of the reference audio + first utterance) |
| 7 | Sequential requests | 4 back-to-back synths OK; latency tracks utterance length |
| 8 | Rapid repeated requests | burst of 12 → 1 in-flight + 4 queued, 7 `tts busy`; no pile-up |
| 9 | Memory accumulation | RSS plateaus ~6.7 GB across sequential requests after gc — **no accumulation observed** |
| 10 | Interaction responsiveness | static path ~0 ms server-side; dynamic path always async — worker thread + bounded queue never block the WS loop |

## Dynamic path detail (OmniVoice, CPU)

| Quantity | Value |
|---|---|
| Warm synthesis, 2.9 s utterance | 19.0 s → **RTF ≈ 6.5** |
| Warm synthesis, longer utterances | up to ~22 s → **RTF ≈ 4.4–6.5** |
| Output | 24 kHz mono float32, finite, peak 0.68 |
| Peak RSS | ~6.5 GB during inference; ~6.7 GB plateau across requests |

**OmniVoice is not real-time on CPU.** RTF 4–6.5× is consistent with the earlier project-side estimate (~8.9×). This is the primary reason the architecture keeps the static path for announcements and runs dynamic synthesis off the main loop.

Model assets verified present on disk (no re-download needed): `g-omnivoice` main 2.45 GB, `audio_tokenizer` 805 MB, `whisper-large-v3-turbo` 1.62 GB (auto-ASR for reference audio).

## Static path detail

- Routing decision 0.1 ms (dictionary lookup on canonical text / `announce_id`).
- WAV files are read per-request and streamed; the service does **not** cache decoded audio in RAM — 125 files × ~4 s × 48 KB is cheap to re-read and avoids unbounded audio caching by construction.
- Output contract identical to the VieNeu service (24 kHz mono PCM16): Godot playback latency is unchanged from the existing path.

## Backpressure

- Single worker thread, `QUEUE_MAX=4`: a burst of 12 requests admitted 1 in-flight + 4 queued; the rest received `tts busy` immediately (~ms) instead of queueing unbounded work.
- VieNeu fallback proxy round-trip (fake engine): **11.6 ms** — bounded by its own timeout; it is only reached when the OmniVoice path raises.

## 16 GB coexistence assessment

OmniVoice alone holds ~6.5 GB resident. Co-resident stack estimate:

- OmniVoice (loaded): ~6.5 GB
- Whisper/PhoASR STT + YOLOv8n + Godot + OS: several GB more

Tight but workable. Recommendations:

1. **Load order**: let YOLO/STT warm up first; OmniVoice lazy-loads on first dynamic request, so a static-only session never pays its 6.5 GB.
2. **Dynamic is async-only by design** — the 18–22 s latency means announcements must always route `static`; dynamic replies should be treated as "nice to have" and droppable by the client.
3. **One-shot warmup** option: first real request pays ~38 s (load + Whisper ASR of the reference). A startup warmup request would move this cost off the interaction path.
4. Do not increase `QUEUE_MAX` — at ~20 s per synthesis, deeper queues only defer `tts busy` by minutes.

## Status: **PASS WITH WARNINGS**

Everything required by Phase 4 works — lazy load, model reuse, bounded queue, no blocking, no memory accumulation, clean output. The warnings are quantitative, not functional: dynamic synthesis is far from real-time on CPU and the resident set leaves limited headroom for the rest of Ariadne. No real-time claim is made.
