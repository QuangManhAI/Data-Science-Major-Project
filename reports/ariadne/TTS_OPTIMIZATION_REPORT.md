# TTS Optimization Report — Adaptive Voice / OmniVoice Pipeline

**Phase:** 5 — TTS performance optimization
**Status:** ANALYSIS COMPLETE — recommendations prioritized, no code changed
**Scope:** `sim_vision/python/tts/` hybrid pipeline (static → OmniVoice → VieNeu fallback)
**Basis:** every figure below is cited from the measured results in
`reports/ariadne/TTS_PERFORMANCE_REPORT.md` — no new benchmarks were run for this
document. Code citations use `file:line` anchors verified in this pass.

---

## 1. Measured baseline (from TTS_PERFORMANCE_REPORT.md)

| Metric | Measured value | Source area |
|---|---|---|
| Cold start (first real request) | **37.8 s** — weights + Whisper auto-ASR of reference + first utterance | OmniVoice first-call |
| Warm synthesis | **18–22 s**, RTF ≈ **4.4–6.5×** (2.9 s utterance → 19.0 s) | OmniVoice steady state |
| Peak RSS | ~**6.5 GB** (plateau ~6.7 GB, no accumulation across requests) | memory profile |
| Static route decision | **0.1 ms**; WAV streamed per request (no RAM caching) | `static_audio.py` path |
| Burst of 12 requests | 1 in-flight + 4 queued + **7 × `tts busy`** | queue backpressure |
| VieNeu fallback proxy RTT | **11.6 ms** (fake engine; transport only, excludes real synthesis) | fallback leg |
| Output contract | 24 kHz mono PCM16, peak ≈ 0.68 after −20 dBFS normalization | `postprocess` |
| On-disk assets | g-omnivoice **2.45 GB** + audio tokenizer **805 MB** + whisper-large-v3-turbo **1.62 GB** | model dirs |
| Overall verdict | **PASS WITH WARNINGS** | report header |

---

## 2. Finding F1 — the 37.8 s cold start is only partially pre-loadable

### Evidence

- `hybrid_tts_server.py:89–91` — `--preload` calls `engine._ensure_model()` and
  nothing else.
- `omnivoice_engine.py:30–41` — `_ensure_model()` loads
  `g-group-ai-lab/g-omnivoice` with `device_map=self.device_map` (default
  `"cpu"`, `:22`), `dtype=torch.float32`. Weights only.
- `omnivoice_engine.py:57–67` — `synth()` calls
  `model.generate(text, language="vi", ref_audio=str(profile.reference_audio_path))`.
  Because speaker `metadata.json` files carry no reference transcript, only
  `ref_audio` is passed, so the model must run **Whisper auto-ASR on the
  reference clip inside the first `generate()` call**.
- whisper-large-v3-turbo (1.62 GB) is part of the on-disk footprint and is loaded
  lazily by the model on first use — `--preload` does not touch it.

### Consequence

Even a service started with `--preload` still hands the first real user request a
large fraction of the 37.8 s: the Whisper ASR pass plus the first-utterance
compilation/allocation costs remain inside `generate()`. The performance
report's "warm" figures (18–22 s) confirm this — the delta between cold (37.8 s)
and warm (~19 s) is the portion preload cannot reach.

### Recommendation R1 (highest priority): one-shot warmup synthesis at startup

After `_ensure_model()` succeeds, run **one real `generate()` call** (a short
canonical utterance through `Synthesizer.speak`, e.g. one of the
`ANNOUNCEMENTS` texts in `static_audio.py:17`) against the default speaker's
reference audio, before the WS listener accepts connections. This moves:

- the Whisper reference-ASR pass,
- first-utterance graph/allocation warm-up,
- codec/tokenizer lazy loads,

…all off the interaction path. The caller-visible cold start drops from ~38 s to
the warm ~19 s, and the warmup output lands in `TtsCache` (see F2) so it is not
wasted. Startup ordering guidance from the performance report stands: load YOLO
and STT first, run the TTS warmup concurrently with the rest of service bring-up,
and gate readiness on it — not on wall-clock delay.

**Constraint:** warmup must go through the same `Synthesizer.speak` path
(`tts_engine.py:189–200`) so normalization, cache keying, and postprocessing are
exercised identically to production traffic. Do not warm the engine directly —
that would skip `text_for_tts` and produce an un-cacheable result shape.

---

## 3. Finding F2 — warm synthesis at RTF 4.4–6.5× cannot be made interactive by tuning alone

### Evidence

- 18–22 s for a ~3 s utterance on CPU fp32 (`omnivoice_engine.py:22,41`:
  `device_map="cpu"` default, `dtype=torch.float32`). RTF 4.4–6.5× means the model
  produces audio ~5× slower than realtime.
- The `generate()` call surface (`omnivoice_engine.py:67`) exposes only
  `text`, `language="vi"`, and `ref_audio` — **no sampling or length knobs are
  wired** (no temperature/top-p/max-token arguments are passed today).
- `config.py:22` — `MAX_TEXT_CHARS = 300` caps input length.
- `tts_engine.py:191` — spoken text is `text_for_tts(text)` output; the
  cache key is `sha1(spoken + voice + model_version)`
  (`tts_engine.py:142`).
- `tts_engine.py:146–169` — `TtsCache` is a **persistent on-disk** WAV cache in
  `data/tts_cache/` (atomic `tmp` + `replace`), so repeat phrases are free on
  every subsequent request, across restarts.
- `static_audio.py:17` — five pre-baked announcement ids
  (`greeting`, `go_straight`, `internal_med`, `ask_room`, `thanks`) resolve to
  cloned WAVs in **0.1 ms**, bypassing the model entirely.

### Consequence

Generation-parameter tuning cannot bridge a 5× RTF gap to interactive latency on
this hardware. The realistic optimization surface is **traffic shaping**: route
as much production text as possible to the two zero-model-cost paths (static
WAVs, disk cache) and shrink what reaches `generate()`.

### Recommendation R2: expand static-route coverage

The static leg is the only path measured at interactive speed (0.1 ms). Levers:

1. **Enlarge `ANNOUNCEMENTS`** (`static_audio.py:17`) to cover every fixed robot
   phrase the NLU policy can emit. `voice/responses.py` FIXED strings and the
   `policy.all_responses()` enumeration (225 conditioned variants, Phase 3b) are
   the authoritative inventory — every one that is speaker-stable is a static
   WAV candidate.
2. Prefer `announce_id` requests over free text where the client knows the
   phrase: `tts_router.py:85` resolves `announce_id` directly, skipping even
   `match_text` NFC normalization.
3. Keep `read_wav_pcm16` (`tts_router.py:40`) as the hard validator — a
   malformed static WAV already degrades gracefully to OmniVoice → fallback.

### Recommendation R3: protect and exploit the disk cache

1. `Synthesizer.speak` already caches every synthesized utterance — the highest-
   value optimization is **cache warming**: pre-synthesize the conditioned
   response set (R2's inventory minus the static-covered subset) during the R1
   warmup window or an offline batch job, keyed by the same
   `cache_key(spoken, voice, model_version)`.
2. Cache key includes `model_version` (`config.py:30,37`), so model upgrades
   invalidate cleanly — do not hand-edit cache files.
3. `TTS_CACHE_DIR` is env-overridable (`config.py:14`) — point it at persistent
   storage in deployment so cache survives restarts.

### Recommendation R4: shrink what reaches `generate()`

1. `MAX_TEXT_CHARS = 300` (`config.py:22`) is the only text-length control.
   Synthesis time scales with token count; upstream (dialogue/policy) should
   keep utterances short and split long replies into separate requests — which
   also improves queue interleaving (F3).
2. `text_for_tts` normalization runs before the cache key, so normalization
   changes are safe (they simply produce new keys).
3. Reference audio length is fixed per speaker profile — prefer speakers with
   short, clean references (the registry's `SpeakerProfile.reference_audio_path`)
   since reference encoding cost is paid inside `generate()`.
4. If future work exposes generation knobs (the model's `generate` accepts more
   than the three args currently wired at `omnivoice_engine.py:67`), candidates
   in priority order: max token/step caps, sampling temperature, and a
   precomputed reference transcript to skip Whisper ASR per request. **None of
   these are available without code changes and are listed for completeness
   only — this report changes no code.**

### Recommendation R5 (deployment-level, flagged not prescribed)

CPU fp32 is the measured bottleneck. `device_map` is a constructor parameter
and `dtype` a constant in the load call (`omnivoice_engine.py:22,41`), so a GPU or quantized deployment is a
config change, not a redesign — but it is outside this project's current
hardware envelope and is noted only so the 18–22 s figure is not mistaken for a
code defect. Do **not** chase sub-realtime on the current box; win on routing.

---

## 4. Finding F3 — backpressure is correct as designed; `QUEUE_MAX` must not be raised

### Evidence

- `tts_server.py:114–118` — one worker task drains
  `asyncio.Queue(maxsize=QUEUE_MAX)`; the queue holds at most 4 pending jobs
  **in addition to** the in-flight synthesis.
- `tts_server.py:138–141` — `put_nowait` → `asyncio.QueueFull` → immediate
  `"tts busy"` error frame. Backpressure is explicit, fast, and observable.
- Burst of 12 → 1 in-flight + 4 queued + 7 busy. With ~19 s warm synthesis,
  a full queue implies ~95 s of pending work; the 7 rejected callers learn this
  in milliseconds instead of timing out at the end of the pipe.
- `config.py:20` — `TTS_TIMEOUT_S = 8.0` applies to the **VieNeu fallback**
  WS call (`tts_router.py:49`), not to OmniVoice synthesis. The fallback leg is
  transport-level (11.6 ms RTT measured with a fake engine), so 8 s remains
  generous there.
- Per the prior constraint and the performance report's own recommendation:
  **do not increase `QUEUE_MAX`.**

### Consequence

Raising `QUEUE_MAX` would convert fast rejections into silent 60–100 s waits —
strictly worse UX under a 19 s/request service rate. The queue is doing its job.

### Recommendation R6: work with the bounded queue, not against it

1. **Caller side:** treat `tts busy` as a retryable, backpressure signal —
   exponential backoff, and prefer re-issuing as an `announce_id` or cached
   phrase (R2/R3) where possible.
2. **Reduce offered load:** every static/cache hit is a request that never
   touches the queue. R2+R3 are also the queue fix.
3. **Split long utterances** (R4.1) so per-request service time drops and queue
   turnover improves — five 4 s jobs interleave better than one 19 s job when
   multiple clients compete.
4. **Keep the single-worker design** (`tts_server.py:114`): the model is a
   shared ~6.5 GB RSS resource; parallel workers would multiply memory, not
   throughput. Concurrency belongs upstream of the queue (routing), not inside
   it.
5. Do not lengthen `TTS_TIMEOUT_S` to accommodate OmniVoice — it only governs
   the fallback leg, where it is already an order of magnitude above measured
   RTT.

---

## 5. Priority summary

| # | Recommendation | Expected effect (vs. measured baseline) | Cost |
|---|---|---|---|
| R1 | One-shot warmup `generate()` after `_ensure_model()` | first request 37.8 s → ~19 s; moves Whisper ASR + lazy loads off interaction path | small — server startup only |
| R2 | Expand static `ANNOUNCEMENTS` to cover FIXED/conditioned policy phrases | covered phrases: 19 s → **0.1 ms**; removes queue pressure | medium — clone WAVs per speaker |
| R3 | Pre-warm `TtsCache` with conditioned response set | repeats: 19 s → disk read (~ms) | low — batch job, reuse `Synthesizer.speak` |
| R4 | Shorter utterances upstream; prefer short clean references | sublinear synthesis-time reduction; better queue turnover | low — policy-level |
| R5 | GPU/quantized deployment (future) | the only lever that could approach realtime | high — hardware, out of scope |
| R6 | Backoff on `tts busy`; keep `QUEUE_MAX=4`, single worker | preserves fast-reject semantics under load | low — client guidance |

**Explicit non-actions** (validated against the code): no `QUEUE_MAX` increase;
no extra workers; no `TTS_TIMEOUT_S` change; no RAM caching of static WAVs
(the per-request read is already 0.1 ms); no generation-knob changes (none are
exposed at `omnivoice_engine.py:67` today).

## 6. Re-verification plan (input to Phase 9 regression)

If any of R1–R4 are later implemented, re-measure with the same harness that
produced `TTS_PERFORMANCE_REPORT.md` and compare against: cold start 37.8 s,
warm 18–22 s / RTF 4.4–6.5×, static 0.1 ms, burst 12 → 5 served / 7 busy,
fallback RTT 11.6 ms, peak RSS ~6.5 GB, output peak ~0.68. Any implementation
that regresses output normalization (−20 dBFS, 24 kHz mono PCM16,
`tts_engine.py:124–140`) or the static-route contract
(`tts_router.py:40–47`) fails regardless of speed.
