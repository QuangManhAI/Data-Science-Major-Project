# src/eval — Evaluation Layer

- **Motivation/Background**: Separates deterministic offline evaluation logic from training and exploration notebooks.
- **Purpose**: Document the pure evaluation contract under `src/eval/` with mandatory 5W1H reporting.
- **Overview Pipeline**: Saved checkpoints + held-out loaders -> `src/eval/` -> `experiments/results/`.
- **Detailed Plan**: § Overview; § Rules.
- **References**: [src/README.md](../README.md), [RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md)
- **Created**: 2026-10-21T13:01:04+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

---

What belongs here:

- `evaluate_model.py` — test-set evaluation: loss, top-1 accuracy, per-class
  accuracy, confusion matrix, optional isolated-subset metrics.

## Rules

- Evaluation functions are pure: take (model, loader, device) and return
  metric dicts — no training side effects.
- Every reported metric carries 5W1H context
  ([agents/rules/RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md)).

See [docs/phases/README.md](../../docs/phases/README.md).
