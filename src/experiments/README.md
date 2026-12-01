# src/experiments — Experiment Scripts

- **Motivation/Background**: Coordinates multi-run ablations and benchmarks without duplicating core training or eval modules.
- **Purpose**: Document orchestration conventions for CLI experiment runners under `src/experiments/`.
- **Overview Pipeline**: Experiment CLI scripts -> `experiments/results/` + `docs/experiments/` reports.
- **Detailed Plan**: § Overview; § Rules.
- **References**: [src/README.md](../README.md), [docs/experiments/README.md](../../docs/experiments/README.md), [SMOKE_TEST_CHECKLIST.md](../../agents/templates/SMOKE_TEST_CHECKLIST.md)
- **Created**: 2026-10-21T13:01:04+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

---

Long-running experiment pipelines (benchmarks, meta-model training, ablations)
live here as CLI scripts: `python -m src.experiments.<experiment>`.

## Rules

- Every experiment script persists its own outputs (JSON/NPZ/state dicts)
  under `experiments/results/<experiment>/` and indexes them in
  [experiments/results/README.md](../../experiments/results/README.md) with
  5W1H context.
- Document each experiment in
  [docs/experiments/README.md](../../docs/experiments/README.md) from
  [EXPERIMENT_TEMPLATE.md](../../agents/templates/EXPERIMENT_TEMPLATE.md).
- Smoke-test before real runs
  ([SMOKE_TEST_CHECKLIST.md](../../agents/templates/SMOKE_TEST_CHECKLIST.md)).
