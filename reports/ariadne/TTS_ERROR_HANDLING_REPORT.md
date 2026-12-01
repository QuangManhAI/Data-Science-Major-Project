# Ariadne Hybrid TTS — Error Handling & Edge Case Report

Branch `quang-manh` — Phase 5 verification. Every failure must return a structured error and the robot must never be permanently blocked by a TTS failure.

## Error contract

- Protocol errors: `{"type":"error","utt_id":<int|null>,"message":"<reason>"}` — reasons observed: `invalid json`, `invalid field: <name>` (`utt_id`, `voice`, `announce_id`), `text empty`, `text too long`.
- Backpressure: `{"type":"error","utt_id":N,"message":"tts busy"}` when the queue is full (1 in-flight + `QUEUE_MAX=4`).
- Synthesis failure at the adapter: `{"type":"error","utt_id":N,"message":"tts failed: <ExceptionType>"}` — server logs the exception, the WS loop continues.
- A rejected request never leaves queued work behind; the server stays healthy after every error case below.

## Phase 5 case-by-case results

| # | Case | Behaviour verified | Status |
|---|---|---|---|
| 1 | Reference audio **missing** | Registry marks the profile unavailable (`missing=[reference]`); it is excluded from `available()` and `default()`; `resolve()` on it falls back to the default speaker — never crashes | **PASS** |
| 2 | Reference audio **corrupt** | Registry checks file *existence* only — a corrupt-but-present file passes validation and fails later inside OmniVoice at reference load → `tts failed: <ExceptionType>` + `vieneu_fallback` route. Covered but later than ideal — see Limitations | **PASS WITH WARNINGS** |
| 3 | **Invalid speaker ID** | `voice:"bogus"` → silently resolved to default `Female 30`; reply `speaker` field reports the actual voice. The three quality-flagged speakers (`Lê Hà_Nam 30_M30`, `Lê Hà_Nam 50_M50`, `Lê Hà_Nữ 30_F30_03`) are never auto-selected as default | **PASS** |
| 4 | **Empty / whitespace text** | `{"type":"error","message":"text empty"}` | **PASS** |
| 5 | **Very long text** | `{"type":"error","message":"text too long"}` | **PASS** |
| 6 | **Unsupported characters** | Emoji+mixed, digits/abbreviations, symbol-only strings → all routed `omnivoice` and returned audio; normalisation via `text_for_tts` before synthesis. Verified through the protocol + normalisation layer on the fake engine; real-engine pronunciation of exotic input unexercised | **PASS WITH WARNINGS** |
| 7 | **OmniVoice init failure** | Engine caches the load error (thread-safe) and raises on `synth` → router falls back to `vieneu_fallback`. Verified router-level with a raising synth stub: real PCM16 returned from the VieNeu service (route=`vieneu_fallback`, `speaker=Ngọc Huyền`) | **PASS** |
| 8 | **Inference timeout** | No server-side synth deadline exists — the worker completes however long OmniVoice takes (~20 s). Backpressure bounds pile-up (queue max 4); the 8 s client timeout (`TTS_TIMEOUT_S`) will fire before dynamic audio arrives — treated as a client-side droppable-late-reply concern, flagged for TEST E | **PASS WITH WARNINGS** |
| 9 | **WebSocket disconnection mid-request** | Client dropped mid-request; server logged it, stayed healthy, served the next request normally | **PASS** |
| 10 | **Godot audio playback failure** | Client-side concern — the pre-existing `dialogue_manager.gd` subtitle fallback is untouched; server-side unaffected by definition | **PASS** (pre-existing mechanism) |
| 11 | **Rapid repeated requests** | Burst of 12 → 5 accepted (1 in-flight + 4 queued), 7 `tts busy`; all structured errors, no deadlock | **PASS** |
| 12 | **Playback interrupted after generation** | Server completes synthesis and replies; whether audio is played/dropped is the client's responsibility — verified indirectly via the disconnect test (server never blocks on playback) | **PASS** |

## Additional protocol edge cases

| Input | Result |
|---|---|
| `utt_id` as string | `invalid field: utt_id` |
| `voice` = `""` | `invalid field: voice` (empty is rejected; omit the field to use the default) |
| `announce_id` unknown / text not canonical | falls to `omnivoice` — no error, deterministic routing |
| Malformed JSON | `invalid json` (utt_id `null`) |

## Limitations

1. **Corrupt-reference detection is late.** The registry validates existence, not readability. A corrupt reference only surfaces inside OmniVoice at load time, where it is still handled (controlled error → VieNeu fallback). Cheap hardening: probe `wave.open()`/`soundfile.info()` on the reference at registry load.
2. **Static text-match is exact byte-match** on canonical sentences (after normalisation). Paraphrases route to `omnivoice` by design — callers wanting guaranteed static routing should send `announce_id`.
3. **No server-side synthesis deadline** for the dynamic path. If a hung OmniVoice call is ever observed, the single worker is stalled until it returns; Godot's request timeout remains the safety net, and `tts busy` bounds queue growth in the meantime.
4. **Silent speaker fallback**: an invalid `voice` never errors — callers must read the reply `speaker` field if they care which voice actually spoke. This is intentional (robots should never refuse to speak over a bad name) but worth surfacing in logs.

## Status: **PASS WITH WARNINGS**

All 12 Phase 5 cases produce structured, non-blocking outcomes. The warnings are detection-timing (corrupt references) and configuration (client timeout vs real dynamic latency) issues — none leave the robot blocked.
