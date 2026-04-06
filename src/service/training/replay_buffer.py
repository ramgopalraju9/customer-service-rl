"""
ReplayBuffer — circular experience storage for off-policy SAC training.

Stores (observation, action, reward, next_observation, done) transitions as
pre-allocated numpy arrays for memory efficiency. Supports uniform random
sampling for batch updates.
"""

import numpy as np

from src.core.constants import env_observation_dim, env_action_dim


class ReplayBuffer:
    """
    Fixed-capacity replay buffer backed by pre-allocated numpy arrays.

    Args:
        capacity:        Maximum number of transitions to store.
        observation_dim: Observation vector dimensionality (default: 82).
        action_dim:      Number of action dimensions to store (1 for discrete).
    """

    def __init__(
        self,
        capacity: int,
        observation_dim: int = env_observation_dim,
        action_dim: int = 1,  # discrete action → single int stored as float
    ):
        self.capacity = capacity
        self.observation_dim = observation_dim
        self.action_dim = action_dim

        # Pre-allocate arrays
        self.observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

        self._ptr = 0       # next write position
        self._size = 0      # current number of stored transitions

    @property
    def size(self) -> int:
        """Number of transitions currently in the buffer."""
        return self._size

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """
        Store one transition. Overwrites oldest when at capacity.

        Args:
            obs:      Observation vector, shape (observation_dim,).
            action:   Discrete action index.
            reward:   Scalar reward.
            next_obs: Next observation vector, shape (observation_dim,).
            done:     Episode termination flag.
        """
        self.observations[self._ptr] = obs
        self.actions[self._ptr] = float(action)
        self.rewards[self._ptr] = reward
        self.next_observations[self._ptr] = next_obs
        self.dones[self._ptr] = float(done)

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict:
        """
        Sample a uniform random batch of transitions.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            dict with keys: observations, actions, rewards,
            next_observations, dones — each np.ndarray.

        Raises:
            ValueError if batch_size > current buffer size.
        """
        if batch_size > self._size:
            raise ValueError(
                f"Cannot sample {batch_size} from buffer of size {self._size}"
            )

        indices = np.random.randint(0, self._size, size=batch_size)
        return {
            "observations": self.observations[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_observations": self.next_observations[indices],
            "dones": self.dones[indices],
        }

    def __len__(self) -> int:
        return self._size
