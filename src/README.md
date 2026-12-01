# src — Core Modules (SoC Layers)

- **Motivation/Background**: Separation of Concerns keeps data, models, training, evaluation, experiments, and utilities decoupled so each layer can be developed, tested, and audited independently.
- **Purpose**: Document the `src/` package layout and enforce the rule that training runs only from scripts — never from notebooks.
- **Overview Pipeline**: `src/data` -> `src/models` -> `src/training` -> `src/eval`; `src/experiments` orchestrates; `src/utils` shared helpers.
- **Detailed Plan**: § Layers table; § Hard rules.
- **References**: [FOLDER_STRUCTURE.md](../agents/rules/FOLDER_STRUCTURE.md), [LOGGING_CHECKPOINT_RULES.md](../agents/rules/LOGGING_CHECKPOINT_RULES.md), [src/data/stt/README.md](data/stt/README.md).
- **Created**: 2026-10-21T13:01:04+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]


## Layers

| Package | Responsibility | Phase doc |
|---|---|---|
| [src/data](data/README.md) | Loading, transforms, dataloaders, statistics | [docs/phases/README.md](../docs/phases/README.md) |
| [src/models](models/README.md) | Model builders, freeze/unfreeze strategies | [docs/phases/README.md](../docs/phases/README.md) |
| [src/training](training/README.md) | Training loop, full-state checkpoints, CLI entry points | [docs/phases/README.md](../docs/phases/README.md) |
| [src/eval](eval/README.md) | Metrics, confusion matrices, evaluation scripts | [docs/phases/README.md](../docs/phases/README.md) |
| [src/experiments](experiments/README.md) | Long-running experiment scripts | [docs/phases/README.md](../docs/phases/README.md) |
| [src/utils](utils/README.md) | run_logger, checkpoint_utils, shared helpers | — |

## Rules

- **Training happens only in scripts** — notebooks load artifacts and analyze.
- Every script must pass a smoke test before a real run
  ([agents/templates/SMOKE_TEST_CHECKLIST.md](../agents/templates/SMOKE_TEST_CHECKLIST.md)).
- Checkpoint/logging format follows
  [[LOGGING_CHECKPOINT_RULES.md](../agents/rules/LOGGING_CHECKPOINT_RULES.md)]([LOGGING_CHECKPOINT_RULES.md](../agents/rules/LOGGING_CHECKPOINT_RULES.md)).
