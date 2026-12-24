"""Tests for ONNX-first PhoBertIntent loading and inference (zero torch dependency)."""

from __future__ import annotations

import pytest

from nlu import config
from nlu.phobert_intent import PhoBertIntent


def test_phobert_onnx_loads_and_predicts() -> None:
    model_dir = config.resolve_phobert_ft_dir()
    if not (model_dir / "model.int8.onnx").is_file():
        pytest.skip(f"PhoBERT ONNX INT8 model not installed at {model_dir}")

    clf = PhoBertIntent(model_dir, device="cpu")
    assert clf.backend == "onnx"
    assert clf.device == "cpu"
    assert clf.model is None

    preds = clf.predict("cứu với có người ngất xỉu cấp cứu")
    assert len(preds) == len(config.INTENTS)
    total = sum(p for _, p in preds)
    assert total == pytest.approx(1.0, abs=1e-4)
    assert preds[0][0] == "cap_cuu"
