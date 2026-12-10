"""Unit tests for Pure-Vision (Zero LiDAR) RL Environment and Observation Space."""

import math
import numpy as np
import pytest
import torch

from src.models.ppo_agent import ACT_DIM, OBS_DIM_PURE_VISION, PPOHospitalAgent
from src.training.hospital_env import TaskPhase
from src.training.hospital_env_pure_vision import (
    HospitalPureVisionEnv,
    PENALTY_DOCTOR_PROXIMITY,
    compute_5_sector_depth,
)


def test_pure_vision_obs_dimension():
    env = HospitalPureVisionEnv(env_mode="solo")
    obs = env.reset()
    assert obs.shape == (29,), f"Expected 29-D observation, got {obs.shape}"
    assert obs.dtype == np.float32


def test_pure_vision_agent_forward():
    agent = PPOHospitalAgent(obs_dim=OBS_DIM_PURE_VISION, act_dim=ACT_DIM)
    dummy_obs = torch.zeros((4, 29), dtype=torch.float32)
    action, logp, entropy, val = agent.get_action_and_value(dummy_obs)
    assert action.shape == (4, 2)
    assert val.shape == (4,)


def test_5_sector_depth_mapping():
    walls = {1: np.array([[12.0, -9.0, 12.0, 9.0]], dtype=np.float32)}
    # Obstacle bounding box right in the center (cx = 0.0, h = 0.8)
    boxes = [{"cx": 0.0, "h": 0.8}]
    sectors = compute_5_sector_depth(
        robot_x=0.0,
        robot_z=0.0,
        robot_yaw=0.0,
        fl=1,
        structure_walls=walls,
        obstacle_boxes=boxes,
    )
    assert sectors.shape == (5,)
    # Center sector (index 2) should have high obstacle proximity >= 0.8
    assert sectors[2] >= 0.8, f"Expected Center sector >= 0.8, got {sectors[2]}"


def test_doctor_channel_and_avoidance():
    act = np.array([0.0, 0.0], dtype=np.float32)

    # Baseline step with no doctor present
    env_base = HospitalPureVisionEnv(env_mode="full")
    env_base.doctor_active = False
    _, r_no_doc, _, _ = env_base.step(act)

    env = HospitalPureVisionEnv(env_mode="full")
    env.doctor_active = True
    env.doctor_x = env.robot_x
    env.doctor_z = env.robot_z - 1.2  # 1.2m directly in front of robot
    env.robot_yaw = 0.0  # Facing north (-Z)
    obs = env._get_obs()

    # Doctor channel is obs[9..12]
    doc_seen = obs[9]
    doc_h = obs[11]
    assert doc_seen > 0.5, "Doctor should be visually detected in front of camera"
    assert doc_h > 0.35, f"Doctor height should be significant at 1.2m, got {doc_h}"

    # Step should trigger rebalanced doctor avoidance + visual obstacle penalty (D-068: PENALTY_DOCTOR_PROXIMITY = -0.30)
    _, r, _, _ = env.step(act)
    assert r < PENALTY_DOCTOR_PROXIMITY, f"Expected doctor avoidance penalty < {PENALTY_DOCTOR_PROXIMITY}, got {r}"
    assert r < r_no_doc - 0.4, f"Expected substantial penalty relative to doctor-free baseline ({r_no_doc}), got {r}"


def test_policy_server_31d_disambiguates_legacy_vs_v3() -> None:
    import sys
    from pathlib import Path

    sim_py = str(Path(__file__).resolve().parents[1] / "sim_vision" / "python")
    if sim_py not in sys.path:
        sys.path.insert(0, sim_py)
    import rl_policy_server as rps

    msg = {
        "type": "rl_state",
        "id": 1,
        "robot": [0.0, 2.0, 0.0, 0.0, 0.0],
        "lidar": [0.5] * 17,
        "patient": [0.0, 0.0],
        "phase": 0,
        "goal": [0.0, 0.0],
        "task_id": 0,
        "depth": [4.0] * 15,
        "dets": [],
    }

    legacy_agent = PPOHospitalAgent(obs_dim=31, act_dim=2)
    legacy_runner = rps.PolicyRunner(legacy_agent, "godot")
    assert legacy_runner.policy_family == "legacy_31d"
    assert not legacy_runner.is_v3
    assert not legacy_runner.is_pure_vision
    legacy_reply = legacy_runner.act(msg)
    assert len(legacy_reply["a"]) == 2
    assert "tilt" not in legacy_reply
    assert float(legacy_runner.last_obs[0]) == pytest.approx(0.5)

    v3_r3_agent = PPOHospitalAgent(obs_dim=31, act_dim=4)
    v3_runner = rps.PolicyRunner(v3_r3_agent, "camera")
    assert v3_runner.policy_family == "engage_v3"
    assert v3_runner.is_v3
    assert v3_runner.is_pure_vision
    v3_reply = v3_runner.act(msg)
    assert len(v3_reply["a"]) == 4
    assert "tilt" in v3_reply and "ask" in v3_reply
