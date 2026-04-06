"""
DAgger-style trajectory harvester — generates a replay pickle of LLM-led
transitions for SAC warm-start.

For each query sampled from the training split:
  1. Run an episode where Gemini picks every action (the OLD orchestration
     behavior — no SAC in the loop).
  2. Record (obs_vec, action_id, reward, next_obs_vec, done) for each step.
  3. With probability `forced_consult_rate`, pick one step of the episode and
     replace the Gemini action with action 12 (consult_llm) so the trained
     policy also sees examples of the oracle action firing and the resulting
     reward cost + next-step advice one-hot.

The pickle produced is consumed by `Trainer.load_warm_start()` to pre-fill
the replay buffer before the first SAC update. Without this the cold-start
policy on the new (13-action, 94-obs) space tends to either never discover
consult_llm or spam it, wasting hundreds of episodes before meaningful
learning begins.

Usage:
    python scripts/harvest_llm_trajectories.py \
        --episodes 500 \
        --out data/dagger_buffer.pkl \
        --forced-consult-rate 0.10
"""

import argparse
import os
import pickle
import random
import sys
from typing import List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import logger
from src.core.constants import env_observation_dim
from src.schemas.environment import CustomerServiceAction


def harvest(
    num_episodes: int,
    out_path: str,
    forced_consult_rate: float,
    seed: int,
) -> None:
    """Run Gemini-led episodes and dump transitions to a pickle file."""
    rng = random.Random(seed)

    # Build env + LLM oracle + DECISION engine. For harvest we need both:
    #   - gemini_engine for action *selection* (old LLM-primary loop)
    #   - llm_oracle so the env can handle injected consult_llm steps
    from src.service.business_tools import create_default_tool_executor
    from src.service.data.query_repository import QueryRepository
    from src.service.environment.customer_service_env import CustomerServiceEnvironment
    from src.service.environment.episode_manager import EpisodeManager
    from src.service.environment.llm_oracle import GeminiLLMOracle, StubOracle, ProbabilisticOracle
    from src.service.environment.observation_builder import ObservationBuilder
    from src.service.environment.reward_calculator import RewardCalculator
    from src.service.orchestration.gemini_engine import GeminiDecisionEngine

    repo = QueryRepository()
    episode_manager = EpisodeManager(query_repository=repo)
    observation_builder = ObservationBuilder(episode_manager=episode_manager)
    reward_calculator = RewardCalculator()
    tool_executor = create_default_tool_executor()

    gemini_engine = GeminiDecisionEngine()
    # During harvest the "oracle" only fires on the forced-consult steps.
    # Use a mix so the data reflects both LLM and stub fallback outcomes.
    stub_oracle = StubOracle()
    gemini_oracle = GeminiLLMOracle(gemini_engine)
    harvest_oracle = ProbabilisticOracle(
        gemini_oracle=gemini_oracle,
        stub_oracle=stub_oracle,
        gemini_prob=0.5,
    )

    env = CustomerServiceEnvironment(
        tool_executor=tool_executor,
        episode_manager=episode_manager,
        reward_calculator=reward_calculator,
        observation_builder=observation_builder,
        llm_oracle=harvest_oracle,
    )

    training_queries = repo.get_training_queries()
    if not training_queries:
        raise RuntimeError("No training queries available in repository")

    observations: List[np.ndarray] = []
    actions: List[int] = []
    rewards: List[float] = []
    next_observations: List[np.ndarray] = []
    dones: List[bool] = []

    forced_consult_count = 0
    gemini_call_count = 0

    for ep_idx in range(num_episodes):
        query = training_queries[ep_idx % len(training_queries)]
        obs = env.reset(query=query, episode_id=f"dagger-{ep_idx}")
        obs_vec = obs.to_numpy()

        # Decide upfront whether this episode includes a forced-consult step.
        # If so, pick which step index will be overridden (1..4, to ensure
        # there's some context when the oracle fires).
        force_consult_at: int = -1
        if rng.random() < forced_consult_rate:
            force_consult_at = rng.randint(1, 3)

        step_idx = 0
        while not obs.done:
            if step_idx == force_consult_at:
                action_id = 12  # consult_llm
                forced_consult_count += 1
            else:
                try:
                    decision = gemini_engine.decide(env.state)
                    action_id = int(decision.get("action_id", 7))
                    gemini_call_count += 1
                except Exception as exc:
                    logger.warning(f"harvest: gemini call failed ({exc}); defaulting to 7")
                    action_id = 7
                # Gemini should never naturally pick 12 in the old prompt;
                # defensively collapse if it does.
                if action_id == 12:
                    action_id = 7
                # Clamp to valid range.
                if not (0 <= action_id <= 12):
                    action_id = 7

            action = CustomerServiceAction(action_id=action_id)
            next_obs = env.step(action)
            next_obs_vec = next_obs.to_numpy()
            reward = float(next_obs.reward if next_obs.reward is not None else 0.0)

            observations.append(obs_vec.astype(np.float32))
            actions.append(int(action_id))
            rewards.append(reward)
            next_observations.append(next_obs_vec.astype(np.float32))
            dones.append(bool(next_obs.done))

            obs = next_obs
            obs_vec = next_obs_vec
            step_idx += 1

        if (ep_idx + 1) % 25 == 0:
            logger.info(
                f"harvest: {ep_idx + 1}/{num_episodes} eps, "
                f"{len(observations)} transitions, "
                f"gemini_calls={gemini_call_count}, forced_consults={forced_consult_count}"
            )

    data = {
        "observations": np.stack(observations).astype(np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "next_observations": np.stack(next_observations).astype(np.float32),
        "dones": np.asarray(dones, dtype=np.float32),
    }

    # Sanity checks before dumping
    assert data["observations"].shape[1] == env_observation_dim, (
        f"obs dim mismatch: {data['observations'].shape[1]} != {env_observation_dim}"
    )
    assert len(data["actions"]) == len(data["observations"])

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(data, f)

    logger.info(
        f"harvest complete: wrote {len(observations)} transitions "
        f"({num_episodes} eps, {forced_consult_count} forced consults) to {out_path}"
    )


def main():
    parser = argparse.ArgumentParser(description="DAgger trajectory harvest")
    parser.add_argument("--episodes", type=int, default=500, help="Number of episodes to harvest")
    parser.add_argument("--out", type=str, default="data/dagger_buffer.pkl", help="Output pickle path")
    parser.add_argument(
        "--forced-consult-rate",
        type=float,
        default=0.10,
        help="Fraction of episodes in which one step is forced to consult_llm (action 12)",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    args = parser.parse_args()

    logger.info(
        f"=== DAgger harvest: {args.episodes} eps → {args.out}, "
        f"forced_consult={args.forced_consult_rate:.2%} ==="
    )
    harvest(
        num_episodes=args.episodes,
        out_path=args.out,
        forced_consult_rate=args.forced_consult_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
