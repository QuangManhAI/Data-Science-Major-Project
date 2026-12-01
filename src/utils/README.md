# src/utils — Shared Helpers

- **Motivation/Background**: Centralizes logging, safe checkpoint loading, and cross-cutting helpers without polluting domain layers.
- **Purpose**: Document shared runtime utilities under `src/utils/` (`run_logger.py`, `checkpoint_utils.py`).
- **Overview Pipeline**: Shared infrastructure imported by `src/training/`, `src/eval/`, and `src/experiments/`.
- **Detailed Plan**: § Overview.
- **References**: [src/README.md](../README.md), [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md)
- **Created**: 2026-10-21T13:01:04+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

---

Cross-cutting utilities used by the other layers:

- `run_logger.py` — real-time logging + rotating files + JSONL history.
- `checkpoint_utils.py` — safe loading (`weights_only=True`), best/last
  checkpoint discovery, run registry lookups.
- Other small helpers as needed (device selection, seeds, path helpers).

Do not put domain logic here — it belongs in the layer that owns it.
