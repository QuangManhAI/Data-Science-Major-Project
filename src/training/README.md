# src/training — Training Layer (scripts only)

- **Motivation/Background**: Enforces script-only reproducible model training with full-state checkpointing and structured run logs.
- **Purpose**: Document training loop conventions and CLI entry points under `src/training/`.
- **Overview Pipeline**: `src/training/<feature>_train.py` -> checkpoints & JSONL history under `experiments/runs/`.
- **Detailed Plan**: § Overview; § Hard rule.
- **References**: [src/README.md](../README.md), [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md)
- **Created**: 2026-10-21T13:01:04+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

---

What belongs here:

- `train_model.py` — the generic training loop: full-state checkpointing
  (model + optimizer + scheduler + RNG + history + config), early stopping,
  resume, TensorBoard hook.
- `run_logger.py` — zero-dependency real-time logging (console progress,
  rotating log files, JSONL per-epoch history).
- `<feature>_train.py` — per-feature CLI entry points that wire data + model +
  loop together and are run with `python -m src.training.<feature>_train`.

## Hard rule

**Training runs only from these scripts.** Notebooks never contain a training
loop; they load artifacts produced here. See
[agents/rules/LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md).

See [docs/phases/README.md](../../docs/phases/README.md).
