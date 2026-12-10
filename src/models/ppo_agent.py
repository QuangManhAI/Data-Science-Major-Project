"""Actor-Critic PPO network (`PPOHospitalAgent`) for hospital navigation & escort.

Supports:
- Legacy 31-D observation space (17-ray LiDAR + 4D YOLO + 4D phase + 3D goal + 3D tether/vel)
- Hybrid 37-D observation space (17-ray LiDAR + 4D YOLO + 4D phase + 3D goal + 2D vel + 3D tether + 4D door)
- Pure Vision V1 29-D observation space (5-Sector Visual Depth + 4D Patient + 4D Doctor + 4D phase + 3D goal + 2D vel + 3D tether + 4D door) — NO LiDAR!
- Pure Vision V2 21-D observation space (5-sector camera depth + 4D Patient + 4D phase + 3D goal + 2D vel + 3D tether) — NO LiDAR!
- Engagement V3 59-D observation space (V2 21-D + 14-D voice/face/head/dialogue/memory + 6-D obstacle memory + 1-D recovery cue + 12-D person slots + 5-D escorted track)

Action vector (continuous in [-1, 1]^act_dim):
- 2-D navigation (`ACT_DIM = 2`):
  - a_v     -> v     = clamp((a_v + 1) * 0.5 * V_MAX, 0.0, V_MAX)
  - a_omega -> omega = clamp(a_omega * OMEGA_MAX, -OMEGA_MAX, OMEGA_MAX)
- 4-D engagement V3 (`ACT_DIM_V3 = 4`):
  - [a_v, a_omega, a_head_tilt, a_ask] (head pitch target in [-1, 1], ask triggered when a_ask > 0.5)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

OBS_DIM = 31
OBS_DIM_HYBRID = 37
OBS_DIM_PURE_VISION = 29
OBS_DIM_PURE_VISION_V2 = 21
ACT_DIM = 2
V_MAX = 0.8
OMEGA_MAX = 1.2


def _ortho_init(layer: nn.Linear, gain: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)
    return layer


class PPOHospitalAgent(nn.Module):
    """2-layer MLP Actor-Critic (obs_dim -> 128 -> 128) for continuous hospital navigation & escort."""

    def __init__(self, obs_dim: int = OBS_DIM_PURE_VISION, act_dim: int = ACT_DIM, hidden_dim: int = 128) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.actor_backbone = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.actor_mean = _ortho_init(nn.Linear(hidden_dim, act_dim), gain=0.01)
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.5))

        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.actor_backbone(obs)
        action_mean = torch.tanh(self.actor_mean(features))

        if deterministic:
            action = action_mean
            action_logstd = self.actor_logstd.expand_as(action_mean)
            dist = Normal(action_mean, action_logstd.exp())
            log_prob = dist.log_prob(action).sum(-1)
            entropy = dist.entropy().sum(-1)
            value = self.critic(obs).squeeze(-1)
            return action, log_prob, entropy, value

        action_logstd = self.actor_logstd.expand_as(action_mean)
        dist = Normal(action_mean, action_logstd.exp())

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value
    @staticmethod
    def decode_action(a_v: float, a_omega: float, v_max: float = 0.8, omega_max: float = 1.2) -> tuple[float, float]:
        """Decode normalized network actions [-1, 1] into physical (v [m/s], omega [rad/s])."""
        v = float(np.clip((a_v + 1.0) * 0.5 * v_max, 0.0, v_max))
        omega = float(np.clip(a_omega * omega_max, -omega_max, omega_max))
        return v, omega

