# src/data — Data Pipeline Layer

- **Motivation/Background**: Defines the Separation-of-Concerns data pipeline layer (`src/data/`) separate from stored datasets in `data/`.
- **Purpose**: Document module contracts for dataset loading, transforms, and STT curation helpers (`src/data/stt/`).
- **Overview Pipeline**: `data/audio/` & `data/nlu/` -> `src/data/` utilities & validators -> `src/models/` / `src/training/`.
- **Detailed Plan**: § Overview; § Usage pattern; § Performance notes.
- **References**: [src/README.md](../README.md), [src/data/stt/README.md](stt/README.md), [data/README.md](../../data/README.md)
- **Created**: 2026-10-21T13:01:04+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: ACTIVE]

---

What belongs here:

- `transforms.py` — train/eval augmentation and normalization pipelines.
- `dataloader.py` — the canonical loader(s): dataset → `(train, val, test)`
  `DataLoader`s, download gated on an empty `[data/audio/bronze/](../../data/audio/bronze/README.md)`.
- `dataset.py` / `statistics.py` / `inspection.py` — dataset wrappers,
  statistics, and validation helpers.
- `config.py` — configuration loader (reads `configs/config.yaml`).

Data is stored once under `[data/audio/bronze/](../../data/audio/bronze/README.md)` (single source of truth) — no
re-download and no duplicate copies.

## Usage pattern

```python
from src.data.dataloader import get_loaders
train_loader, val_loader, test_loader = get_loaders(batch_size=64)
```

## Performance notes

- `num_workers = 0` by default (main-process loading) — the safe choice on
  Python 3.14 (see [docs/bugs](../../docs/bugs/README.md) for the
  BrokenPipeError case). Raise it on a stable runtime.
- Never fit scalers/statistics on the full dataset — fit on train only
  (leakage boundary, see
  [ML_PIPELINE_REFERENCE_v4.md](../../docs/references/ML_PIPELINE_REFERENCE_v4.md) §10).

See [docs/phases/README.md](../../docs/phases/README.md) · Active STT tools: [src/data/stt/README.md](stt/README.md).
