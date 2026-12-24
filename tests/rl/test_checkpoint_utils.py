"""Unit tests for src/utils/checkpoint_utils.py (full-state checkpointing & RNG roundtrip)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from src.models.ppo_agent import ACT_DIM, OBS_DIM_PURE_VISION, PPOHospitalAgent
from src.utils.checkpoint_utils import load_checkpoint, save_checkpoint, seed_everything


def test_checkpoint_full_state_and_rng_roundtrip(tmp_path: Path) -> None:
    """Save and reload full checkpoint state including model, optimizer, scheduler, metadata, and RNG."""
    seed_everything(1234)
    model = PPOHospitalAgent(obs_dim=OBS_DIM_PURE_VISION, act_dim=ACT_DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    # Advance model, optimizer, and scheduler one step so states are non-trivial
    obs = torch.randn(4, OBS_DIM_PURE_VISION)
    _, _, _, val = model.get_action_and_value(obs)
    loss = val.pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()

    ckpt_path = tmp_path / "checkpoints" / "roundtrip.pt"
    history = {"train_loss": [1.0, 0.5], "val_r_team": [10.0, 20.0]}
    config = {"seed": 1234, "lr": 3e-4}

    saved = save_checkpoint(
        path=ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
        global_step=250,
        best_val_loss=-20.0,
        best_val_acc=20.0,
        best_epoch=4,
        early_stop_triggered=False,
        history=history,
        config=config,
        seed=1234,
    )
    assert saved.is_file()

    # Sample expected RNG values immediately after save_checkpoint
    expected_py = random.random()
    expected_np = float(np.random.random())
    expected_torch = float(torch.rand(1).item())

    # Perturb RNG states completely before loading
    seed_everything(9999)
    _ = [random.random() for _ in range(10)]
    _ = np.random.random(10)
    _ = torch.rand(10)

    model2 = PPOHospitalAgent(obs_dim=OBS_DIM_PURE_VISION, act_dim=ACT_DIM)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=3e-4)
    scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=2, gamma=0.5)

    loaded = load_checkpoint(
        ckpt_path,
        model=model2,
        optimizer=optimizer2,
        scheduler=scheduler2,
        restore_rng=True,
    )

    assert loaded["epoch"] == 5
    assert loaded["global_step"] == 250
    assert loaded["best_val_loss"] == -20.0
    assert loaded["best_val_acc"] == 20.0
    assert loaded["best_epoch"] == 4
    assert loaded["early_stop_triggered"] is False
    assert loaded["history"] == history
    assert loaded["config"] == config
    assert "timestamp" in loaded and loaded["timestamp"]
    assert "commit" in loaded

    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)
    assert scheduler2.last_epoch == scheduler.last_epoch
    assert optimizer2.state_dict()["state"]

    # RNG streams must match exact post-save continuation
    assert random.random() == expected_py
    assert float(np.random.random()) == expected_np
    assert float(torch.rand(1).item()) == expected_torch
