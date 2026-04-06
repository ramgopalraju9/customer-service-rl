"""Quick smoke test for Step 5 SAC components."""

import numpy as np
import torch

# 1. ReplayBuffer
from src.service.training.replay_buffer import ReplayBuffer

buf = ReplayBuffer(capacity=100, observation_dim=82)
for i in range(10):
    obs = np.random.randn(82).astype(np.float32)
    next_obs = np.random.randn(82).astype(np.float32)
    buf.add(obs, action=i % 12, reward=float(i), next_obs=next_obs, done=(i == 9))

assert buf.size == 10
batch = buf.sample(4)
assert batch["observations"].shape == (4, 82)
assert batch["actions"].shape == (4, 1)
assert batch["rewards"].shape == (4, 1)
print("ReplayBuffer: PASS")

# 2. Networks
from src.service.training.networks import ActorNetwork, CriticNetwork

actor = ActorNetwork(obs_dim=82, action_dim=12)
critic = CriticNetwork(obs_dim=82, action_dim=12)
obs_t = torch.randn(4, 82)
probs, log_probs = actor(obs_t)
assert probs.shape == (4, 12)
assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)
q1, q2 = critic(obs_t)
assert q1.shape == (4, 12)
action_id = actor.get_action(obs_t[0], deterministic=True)
assert 0 <= action_id <= 11
print("Networks: PASS")

# 3. SACAgent
from src.service.training.sac_agent import SACAgent

agent = SACAgent(observation_dim=82, action_dim=12, device="cpu")
obs_np = np.random.randn(82).astype(np.float32)
act = agent.select_action(obs_np, deterministic=False)
assert 0 <= act <= 11
metrics = agent.update(buf.sample(8))
assert "critic_loss" in metrics
assert "actor_loss" in metrics
assert "alpha" in metrics
print(f"SACAgent: PASS (c_loss={metrics['critic_loss']:.4f}, a_loss={metrics['actor_loss']:.4f}, alpha={metrics['alpha']:.4f})")

# 4. Checkpoint round-trip
import tempfile, os

path = os.path.join("checkpoints", "_test_checkpoint.pt")
agent.save(path)
agent2 = SACAgent(observation_dim=82, action_dim=12, device="cpu")
agent2.load(path)
act2 = agent2.select_action(obs_np, deterministic=True)
act1 = agent.select_action(obs_np, deterministic=True)
assert act1 == act2, f"checkpoint mismatch: {act1} != {act2}"
os.remove(path)
print("Checkpoint: PASS")

print("\n=== ALL STEP 5 TESTS PASSED ===")
