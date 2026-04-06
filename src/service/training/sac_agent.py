"""
SACAgent — Soft Actor-Critic for discrete action spaces.

Implements SAC-Discrete (Christodoulou 2019):
  - Actor: categorical policy π(a|s) with entropy regularisation.
  - Critic: twin Q-networks Q1(s), Q2(s) → Q-values for all actions.
  - Alpha: learnable entropy coefficient (when auto_tune_alpha is True).
  - Target networks with Polyak averaging (τ).

All hyperparameters sourced from src.core.constants.
"""

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from src import logger
from src.core.constants import (
    env_observation_dim,
    env_action_dim,
    sac_learning_rate,
    sac_gamma,
    sac_tau,
    sac_alpha,
    sac_auto_tune_alpha,
    sac_hidden_dims,
    training_device,
)
from src.service.training.networks import ActorNetwork, CriticNetwork


class SACAgent:
    """
    SAC-Discrete agent.

    Args:
        observation_dim: Size of observation vector.
        action_dim:      Number of discrete actions.
        device:          'cuda' or 'cpu'.
        lr:              Learning rate for all optimisers.
        gamma:           Discount factor.
        tau:             Polyak averaging coefficient for target networks.
        alpha:           Initial entropy temperature.
        auto_tune_alpha: Whether to learn alpha automatically.
    """

    def __init__(
        self,
        observation_dim: int = env_observation_dim,
        action_dim: int = env_action_dim,
        device: Optional[str] = None,
        lr: float = sac_learning_rate,
        gamma: float = sac_gamma,
        tau: float = sac_tau,
        alpha: float = sac_alpha,
        auto_tune_alpha: bool = sac_auto_tune_alpha,
    ):
        # Resolve device — fall back to cpu if cuda unavailable
        if device is None:
            device = training_device
        self.device = torch.device(
            device if torch.cuda.is_available() and "cuda" in device else "cpu"
        )
        self.gamma = gamma
        self.tau = tau
        self.action_dim = action_dim

        # ── Networks ─────────────────────────────────────────────────────
        self.actor = ActorNetwork(
            obs_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=list(sac_hidden_dims),
        ).to(self.device)

        self.critic = CriticNetwork(
            obs_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=list(sac_hidden_dims),
        ).to(self.device)

        self.critic_target = CriticNetwork(
            obs_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=list(sac_hidden_dims),
        ).to(self.device)

        # Hard-copy critic → target at init
        self.critic_target.load_state_dict(self.critic.state_dict())

        # ── Optimisers ───────────────────────────────────────────────────
        self.actor_optimizer = Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=lr)

        # ── Entropy tuning ───────────────────────────────────────────────
        self.auto_tune_alpha = auto_tune_alpha
        if auto_tune_alpha:
            # Target entropy = -log(1/|A|) * 0.98 (heuristic from SAC-Discrete)
            self.target_entropy = -np.log(1.0 / action_dim) * 0.98
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = Adam([self.log_alpha], lr=lr)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha

        logger.info(
            f"SACAgent initialised (device={self.device}, obs={observation_dim}, "
            f"act={action_dim}, α={self.alpha:.4f}, auto_α={auto_tune_alpha})"
        )

    # ── Action selection ─────────────────────────────────────────────────

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """
        Select action given a single observation.

        Args:
            obs: numpy array, shape (observation_dim,).
            deterministic: If True, take the greedy action.

        Returns:
            Integer action index ∈ [0, action_dim).
        """
        obs_tensor = torch.FloatTensor(obs).to(self.device)
        return self.actor.get_action(obs_tensor, deterministic=deterministic)

    def select_action_with_q(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> Tuple[int, np.ndarray]:
        """
        Select action AND return the full per-action Q-value vector.

        Used by the orchestration demo path so the step trace can show what
        the policy was considering on each step — critical for the hackathon
        judging narrative of "here is what the trained RL agent is thinking."

        Args:
            obs: numpy array, shape (observation_dim,).
            deterministic: If True, take the greedy action (default at inference).

        Returns:
            (action_id, q_values) where q_values has shape (action_dim,).
            Q-values are the per-action min of the twin critics (the same
            pessimistic estimate used by the actor loss).
        """
        obs_tensor = torch.FloatTensor(obs).to(self.device)
        action = self.actor.get_action(obs_tensor, deterministic=deterministic)
        with torch.no_grad():
            q1, q2 = self.critic(obs_tensor.unsqueeze(0) if obs_tensor.dim() == 1 else obs_tensor)
            q_min = torch.min(q1, q2).squeeze(0)
        return int(action), q_min.cpu().numpy()

    # ── Training update ──────────────────────────────────────────────────

    def update(self, batch: dict) -> Dict[str, float]:
        """
        Perform one SAC gradient step on a batch of transitions.

        Args:
            batch: dict from ReplayBuffer.sample() with keys
                   observations, actions, rewards, next_observations, dones.

        Returns:
            dict of scalar metrics: critic_loss, actor_loss, alpha, alpha_loss.
        """
        # Convert numpy → tensors
        obs = torch.FloatTensor(batch["observations"]).to(self.device)
        actions = torch.LongTensor(batch["actions"].astype(int).flatten()).to(self.device)
        rewards = torch.FloatTensor(batch["rewards"]).to(self.device)
        next_obs = torch.FloatTensor(batch["next_observations"]).to(self.device)
        dones = torch.FloatTensor(batch["dones"]).to(self.device)

        # ── 1. Critic loss ───────────────────────────────────────────────
        with torch.no_grad():
            next_action_probs, next_log_probs = self.actor(next_obs)
            next_q1_target, next_q2_target = self.critic_target(next_obs)
            # Soft value: V(s') = Σ_a π(a|s') * [min(Q1, Q2)(s', a) - α log π(a|s')]
            min_q_target = torch.min(next_q1_target, next_q2_target)
            soft_v_next = (next_action_probs * (min_q_target - self.alpha * next_log_probs)).sum(dim=-1, keepdim=True)
            target_q = rewards + (1.0 - dones) * self.gamma * soft_v_next

        q1_all, q2_all = self.critic(obs)
        # Gather Q-values for the actions actually taken
        q1 = q1_all.gather(1, actions.unsqueeze(1))
        q2 = q2_all.gather(1, actions.unsqueeze(1))

        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # ── 2. Actor loss ────────────────────────────────────────────────
        action_probs, log_action_probs = self.actor(obs)
        with torch.no_grad():
            q1_pi, q2_pi = self.critic(obs)
            min_q_pi = torch.min(q1_pi, q2_pi)

        # Actor loss = Σ_a π(a|s) * [α log π(a|s) - Q(s, a)]
        actor_loss = (action_probs * (self.alpha * log_action_probs - min_q_pi)).sum(dim=-1).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # ── 3. Alpha (entropy coefficient) ───────────────────────────────
        alpha_loss_val = 0.0
        if self.auto_tune_alpha:
            # Entropy of current policy
            with torch.no_grad():
                entropy = -(action_probs * log_action_probs).sum(dim=-1).mean()
            alpha_loss = -(self.log_alpha * (entropy - self.target_entropy).detach())
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp().item()
            alpha_loss_val = alpha_loss.item()

        # ── 4. Soft update target networks ───────────────────────────────
        self._soft_update_target()

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha,
            "alpha_loss": alpha_loss_val,
        }

    def _soft_update_target(self) -> None:
        """Polyak averaging: θ_target = τ·θ + (1-τ)·θ_target."""
        for param, target_param in zip(
            self.critic.parameters(), self.critic_target.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )

    # ── Checkpointing ────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save agent state to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        checkpoint = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "critic_target_state_dict": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha": self.alpha,
        }
        if self.auto_tune_alpha:
            checkpoint["log_alpha"] = self.log_alpha.detach().cpu()
            checkpoint["alpha_optimizer"] = self.alpha_optimizer.state_dict()
        torch.save(checkpoint, path)
        logger.info(f"agent checkpoint saved to {path}")

    def load(self, path: str) -> None:
        """Load agent state from disk."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.alpha = checkpoint["alpha"]
        if self.auto_tune_alpha and "log_alpha" in checkpoint:
            self.log_alpha.data.copy_(checkpoint["log_alpha"])
            self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer"])
        logger.info(f"agent checkpoint loaded from {path}")

    # ── Inference factory ────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        device: Optional[str] = None,
    ) -> "SACAgent":
        """
        Build a fresh SACAgent and load a checkpoint into it.

        This is the clean entry point for inference — no training config
        needed, no dependency on trainer state. Used by the orchestration
        pipeline to materialise the policy at demo time.
        """
        agent = cls(device=device)
        agent.load(path)
        agent.actor.eval()
        agent.critic.eval()
        agent.critic_target.eval()
        return agent
