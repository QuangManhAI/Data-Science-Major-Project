# src/models — Model Layer

- **Motivation/Background**: Keeps neural model construction and parameter-group builders isolated from training loops.
- **Purpose**: Document responsibilities and constraints of the `src/models/` package.
- **Overview Pipeline**: `src/data/` -> `src/models/` builders -> `src/training/`.
- **Detailed Plan**: § Overview; § Rules.
- **References**: [src/README.md](../README.md), [PYTORCH_FRAMEWORK_RULES.md](../../agents/rules/PYTORCH_FRAMEWORK_RULES.md)
- **Created**: 2026-10-21T13:01:04+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

---

What belongs here:

- `build_model.py` — model builders (e.g. torchvision pretrained models,
  custom architectures), each exposing a `mode` argument for
  frozen / finetune / full-training variants.
- Freeze/unfreeze helpers, layer-wise LR param groups.

## Rules

- Builders are pure constructors: no training logic, no file I/O beyond
  loading pretrained weights.
- Parameter groups for layer-wise LR decay (LLRD) belong here, not in the
  training loop.

See [docs/phases/README.md](../../docs/phases/README.md).
