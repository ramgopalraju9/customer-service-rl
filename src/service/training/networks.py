"""
SAC Neural Networks — Actor (policy) and Critic (twin Q) for discrete actions.

Architecture follows SAC-Discrete (Christodoulou 2019):
  - Actor outputs a categorical distribution over actions (softmax logits).
  - Critic outputs Q-values for ALL actions simultaneously (no action input concatenation).
  - Entropy is computed from the full categorical distribution.

This is more natural for our discrete 12-action space than the continuous
Gaussian SAC formulation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import List, Tuple

from src.core.constants import (
    env_observation_dim,
    env_action_dim,
    sac_hidden_dims,
    sac_log_std_min,
    sac_log_std_max,
)


def _build_mlp(
    input_dim: int,
    hidden_dims: List[int],
    output_dim: int,
    final_activation: bool = False,
) -> nn.Sequential:
    """Build a simple MLP with ReLU activations."""
    layers = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    if final_activation:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ActorNetwork(nn.Module):
    """
    Discrete policy network.

    Input:  observation vector (obs_dim,)
    Output: action probabilities (action_dim,) via softmax

    For SAC-Discrete, the actor outputs probabilities over actions,
    and entropy is computed as H(π) = -Σ π(a|s) log π(a|s).
    """

    def __init__(
        self,
        obs_dim: int = env_observation_dim,
        action_dim: int = env_action_dim,
        hidden_dims: List[int] = None,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = list(sac_hidden_dims)

        self.net = _build_mlp(obs_dim, hidden_dims, action_dim)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Returns:
            action_probs: (batch, action_dim) — probability of each action.
            log_action_probs: (batch, action_dim) — log probabilities.
        """
        logits = self.net(obs)
        action_probs = F.softmax(logits, dim=-1)
        # Clamp for numerical stability (avoid log(0))
        log_action_probs = torch.log(action_probs + 1e-8)
        return action_probs, log_action_probs

    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> int:
        """
        Select a single action.

        Args:
            obs: Single observation, shape (obs_dim,) or (1, obs_dim).
            deterministic: If True, take argmax; else sample from distribution.

        Returns:
            Integer action index.
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        with torch.no_grad():
            action_probs, _ = self.forward(obs)

        if deterministic:
            return action_probs.argmax(dim=-1).item()
        else:
            dist = Categorical(action_probs)
            return dist.sample().item()


class CriticNetwork(nn.Module):
    """
    Twin Q-network for discrete actions (SAC-Discrete).

    Each Q-network takes only the observation and outputs a Q-value for
    EVERY action: Q(s) -> (action_dim,). This avoids needing to pass
    actions as input.

    Returns Q1(s) and Q2(s) as separate tensors for twin-Q clipping.
    """

    def __init__(
        self,
        obs_dim: int = env_observation_dim,
        action_dim: int = env_action_dim,
        hidden_dims: List[int] = None,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = list(sac_hidden_dims)

        self.q1 = _build_mlp(obs_dim, hidden_dims, action_dim)
        self.q2 = _build_mlp(obs_dim, hidden_dims, action_dim)

    def forward(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            obs: (batch, obs_dim)

        Returns:
            q1_values: (batch, action_dim) — Q-values from network 1
            q2_values: (batch, action_dim) — Q-values from network 2
        """
        return self.q1(obs), self.q2(obs)
