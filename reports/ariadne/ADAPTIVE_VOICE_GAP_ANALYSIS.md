# Adaptive Voice Architecture — Gap Analysis

**Branch:** `integration/adaptive-voice` · **Companion doc:** `PROJECT_STRUCTURE_AUDIT.md`
**Method:** Map the six target layers (Understanding → User Profile → Decision → Adaptive Comm → Voice Selection → Output) onto the codebase as audited, then classify each gap. Constraints honored throughout: incremental refactoring only, preserve entry points (`run.sh`/`run_simulation.py`, individual servers, Godot scenes) and config compatibility; no blind file moves.

**Headline finding:** this is a *gap* analysis, not a *build* analysis — the Understanding, Decision, and Output layers already exist as working code. The two genuinely missing layers are **User Profile** and **Adaptive Comm** (context/persona conditioning). The work is mostly *wiring + one new module*, not greenfield.

---

## 1. Layer-by-layer responsibility map

| Target layer | Existing module(s) | Status | Gap |
|---|---|---|---|
| **Understanding** | `nlu/` — `nlu.py` (rule+PhoBERT orchestrator), `phobert_intent.py`, `slots.py`, `segment.py`, `vi_numbers.py`, `asr_noise.py`; fed by `voice/stt_server.py` + `transcriber.py` | ✅ Substantially built | No confidence-metadata export for downstream layers; no utterance→*speaker-identity* hook (see §2). |
| **User Profile** | — | ❌ Missing | No persistent per-interlocutor state: no age/gender/language-need profile, no who-am-I-talking-to tracking. `dialogue.py` tracks *conversation* state, not *user* state. This is the core Phase 3 build. |
| **Decision** | `nlu/dialogue.py` (clarify/repeat policy) + `nlu/policy.py::decide(...)` | ✅ Built | `decide` picks *what* to say, not *how* to say it — no voice/persona/stylectomy output. Needs a second decision output channel (compatible — see §4). |
| **Adaptive Comm** | `voice/responses.py` + `escort_lines.py` (static line banks), `text_for_tts.py` | ⚠️ Partial | Lines exist but are static — no rewriting/templating conditioned on user profile (formality for elderly, simpler phrasing for children, language fallback). The line banks are the *substrate*; the *conditioning* is missing. |
| **Voice Selection** | `tts/speaker_registry.py` (already exists), `tts/pick_voice.py`, `models/Vie-neu-v3-turbo/gguf/voices/` (26-speaker bank + `manifest.json`), `data/processed/voice_cloning/` (5 curated speakers + profiles) | ⚠️ Partially adaptive | Registry + bank exist, but selection isn't driven by a user profile — nothing upstream feeds it. Phase 4 formalizes the registry schema/eval. |
| **Output** | `tts/tts_server.py` (:8767), `tts/hybrid_tts_server.py` (:8768), `tts_router.py`, `tts_engine.py` (VieNeu), `omnivoice_engine.py`, `pregen.py`/`static_audio/`; Godot `tts_client.gd`/`robot_voice.gd`/`subtitle.gd` | ✅ Built | Speaker parameter plumbing exists; needs a stable slot in the response payload to carry the *chosen* voice (see §4). |

## 2. What's actually missing

1. **User Profile module** — new (proposed `sim_vision/python/user_profile/`): persistent profile per interaction (age band, language, special needs), updated from NLU slots + optionally STT/vision cues.
2. **Adaptive Comm conditioner** — template/rewrite step between `policy.decide` and TTS: picks line variant / adjusts phrasing per profile. Can live inside `nlu/` initially (incremental) and be extracted in Phase 7.
3. **Profile→voice binding** — the single wire connecting User Profile to `pick_voice.py`. Today `pick_voice` has no upstream caller with user context.
4. **Speaker-identity input** — Understanding currently yields intent+slots but not *who spoke*. Phase 4's speaker embeddings (`worker_emb.py`) + voice bank give the machinery; needs a light-weight enrollment/recognition hook (can start rule-based: slot `tôi là...`, gender/age hints).

## 3. Duplicated / overlapping functionality

| Overlap | Resolution |
|---|---|
| `voice/intent.py` vs `nlu/` — parallel intent logic in the voice package. | `nlu/` is the superset (PhoBERT + rules + dialogue). Treat `voice/intent.py` as legacy shim; **do not delete** (other `voice/` modules may import it) — route new work through `nlu/` and deprecate in Phase 7. |
| Two TTS WS servers (`tts_server.py` :8767 vs `hybrid_tts_server.py` :8768) | Keep both — `tts_router.py` already arbitrates engines; hybrid is the adaptive path. Entry points preserved. |
| `configs/config.yaml.example` (pipeline skeleton) vs `*/config.py` (server config) | config.yaml is **not read** by sim servers — don't wire it in now; flag for Phase 7 consolidation. |
| `src/` RL stack vs sim voice pipeline | Parallel, not duplicate — `rl_policy_server` is the only bridge. Keep separate. |

## 4. APIs / contracts that must stay compatible

- **`protocol.py`** — vision WS schema (`parse_frame`/`build_detections`) shared Python↔GDScript. Any field change is cross-language breaking.
- **STT response payload** — Godot `stt_client.gd`/`dialogue_manager.gd` consume {transcript, intent, response_text}. **Extension rule:** profile/voice fields may be *added* (additive = compatible); no renames/removals.
- **`policy.decide(...)`** — signature verified identical across local/adopted versions; evolve internals behind it.
- **TTS request payload** — `tts_client.gd` sends text+speaker params; the chosen-voice slot must slot into the existing speaker field, not a new message type.
- **`Main.is_dialogue_state` / `subtitle` / `active_npc`** — Godot-side names `dialogue_manager.gd` depends on; verified present.
- **Entry points** — `run.sh`, `run_simulation.py`, each server's `__main__`/CLI flags (`--port`, `--model`), Godot `project.godot` scenes. All preserved.
- **Config env vars** — `STT_MODEL_ID`, `HYBRID_TTS_WS_PORT` honored; new modules should follow the same `os.environ.get` pattern rather than a new config system.

## 5. Hardcoded paths & config debt (to fix incrementally, not now)

- **Port collision:** `rl_policy_server.RL_WS_PORT=8768` == `HYBRID_TTS_WS_PORT` default 8768. Hybrid is env-overridable; RL needs `--port`. Document; fix via env-uniformity in Phase 7.
- **Inconsistent env-overridability:** STT + hybrid-TTS honor env vars; YOLO model path (now `resolve_model_path`-tolerant), NLU model path, and RL port don't. User Profile should launch with env overrides from day one.
- **`configs/config.yaml` never materialized** — don't block on it.
- `find_tts_python` hardcodes `.venv-tts` search list — acceptable, but new Python-side deps must respect the two-venv split (TTS isolated).

## 6. Circular-dependency risk assessment

- **Low today:** the graph is a clean DAG Godot→servers→models; `nlu/`, `voice/`, `tts/` don't import each other (they meet only at the WS boundary).
- **New risk:** the natural temptation is `voice/` ↔ `user_profile/` (profile needs slots; adaptive-comm needs profile). Rule: **User Profile consumes NLU output; Adaptive Comm consumes User Profile — never the reverse.** Keep the data flowing downstream only, matching the pipeline order.
- `voice/intent.py` vs `nlu/` is the only existing semantic cycle-adjacent pair — resolved by the deprecation rule above, not by merging.

## 7. Reusable vs refactor-required

| Component | Verdict |
|---|---|
| `nlu/` entire package | **Reuse as-is** — the Understanding/Decision core. |
| `tts/` entire package incl. `speaker_registry`, `pick_voice`, voice bank | **Reuse** — already adaptive-capable; extend registry schema in Phase 4, don't rebuild. |
| `voice/stt_server.py`, `transcriber.py`, `text_norm.py` | **Reuse** — the input path. |
| `responses.py` + `escort_lines.py` + `voice_scripts.json` | **Reuse as substrate** for Adaptive Comm (needs conditioning layer, not rewrite). |
| `detector.py`/`yolo_server.py` | **Reuse** (resolve_model_path adopted). |
| `voice/intent.py` | **Refactor/deprecate** — superseded by `nlu/`; keep shim, route away. |
| `dialogue_manager.gd`, `hospital_npc.gd` | **Reuse** — Phase 2 fixes already in. |
| `configs/config.yaml*` | **Defer** — unused by servers; Phase 7 question. |
| **New `user_profile/` module** | **Build** — the one genuinely new piece; standalone package, env-configured, additive payload fields only. |

## 8. Integration sequence (respects "incremental, entry points preserved")

1. **Phase 3:** create `user_profile/` (new package — no moves); wire stt_server → NLU → `decide` → **[new: profile update → comm condition → pick_voice]** → TTS. All changes are additive payload fields + one pipeline call; entry points untouched.
2. **Phase 4:** extend existing `speaker_registry.py` schema + manifest; formalize `data/processed/voice_cloning/` eval pipeline already scripted in `scripts/voice_cloning/`.
3. **Phase 7:** only *then* consider consolidating `voice/intent.py`→`nlu/`, unifying env-var handling, and the 8768 port collision — as a recorded refactor, not a move-and-break.
