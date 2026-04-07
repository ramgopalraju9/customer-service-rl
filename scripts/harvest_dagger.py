#!/usr/bin/env python3
"""
harvest_dagger.py — DAgger trajectory harvesting using the expert baseline policy.

Runs the deterministic rule-based expert (same as inference.py baseline) through
the RL environment and collects (obs, action, reward, next_obs, done) transitions.
These transitions are saved as a pickle file that the SAC trainer can load as a
warm-start replay buffer via trainer.load_warm_start().

The expert baseline policy knows the optimal tool sequence for each category and
always calls tools in the correct order, then resolves. This gives the SAC agent
strong priors for tool-chaining behaviour during the early training phase.

Usage:
    python scripts/harvest_dagger.py [--episodes 2000] [--output data/dagger_buffer.pkl]
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.constants import action_registry, env_observation_dim
from src.schemas.environment import CustomerServiceAction
from src.schemas.query import QueryData
from src.service.business_tools import create_default_tool_executor
from src.service.data.query_repository import QueryRepository
from src.service.environment.customer_service_env import CustomerServiceEnvironment
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.llm_oracle import StubOracle
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator
from src.service.environment.state_manager import ids_present as parse_ids_present


# ── Expert baseline policy ────────────────────────────────────────────────────

# Category → preferred tool sequence (same as inference.py)
_CATEGORY_TOOL_SEQ = {
    "order_status": ["invoke_order_service", "invoke_logistics_service"],
    "shipping":     ["invoke_logistics_service"],
    "refund":       ["invoke_order_service", "invoke_refund_service"],
    "account":      ["invoke_customer_service"],
    "auth":         ["invoke_customer_service", "invoke_auth_service"],
    "inventory":    ["invoke_inventory_service"],
    "policy":       ["invoke_knowledge_base"],
    "complex":      ["invoke_customer_service", "invoke_order_service"],
}

# Category → required ID key for ID-requiring categories
_CATEGORY_REQUIRED_ID = {
    "order_status": "order_id",
    "refund":       "order_id",
    "shipping":     "tracking_id",
    "inventory":    "product_id",
}

_NAME_TO_ID = {name: aid for aid, (_, name) in action_registry.items()}


def expert_policy(
    category: str,
    tools_called: list,
    step: int,
    max_steps: int,
    query_text: str,
    first_step: bool,
) -> int:
    """
    Expert baseline with ID-awareness: asks for missing IDs on step 1,
    then calls tools in order, then resolves/escalates.
    """
    preferred_tools = _CATEGORY_TOOL_SEQ.get(category, ["invoke_knowledge_base"])

    # Step 1: check if we need to request customer information (missing ID)
    if first_step and category in _CATEGORY_REQUIRED_ID:
        required_id_key = _CATEGORY_REQUIRED_ID[category]
        ids = parse_ids_present(query_text)
        if not ids.get(required_id_key):
            return _NAME_TO_ID["request_customer_information"]

    remaining_tools = [t for t in preferred_tools if t not in tools_called]

    # Safety: if approaching max_steps, take terminal action
    if step >= max_steps - 1:
        if category == "complex":
            return _NAME_TO_ID["escalate_to_human_agent"]
        return _NAME_TO_ID["resolve_query"]

    if remaining_tools:
        return _NAME_TO_ID[remaining_tools[0]]

    # All required tools called — terminate
    if category == "complex":
        return _NAME_TO_ID["escalate_to_human_agent"]
    return _NAME_TO_ID["resolve_query"]


# ── Main harvesting loop ─────────────────────────────────────────────────────

def harvest(num_episodes: int, output_path: str):
    """Run expert episodes and collect transitions."""
    print(f"[DAgger] Harvesting {num_episodes} expert episodes...")
    print(f"[DAgger] Output: {output_path}")

    # Build environment
    repo = QueryRepository()
    em = EpisodeManager(query_repository=repo)
    ob = ObservationBuilder(episode_manager=em)
    rc = RewardCalculator()
    te = create_default_tool_executor()
    oracle = StubOracle()
    env = CustomerServiceEnvironment(
        tool_executor=te,
        episode_manager=em,
        reward_calculator=rc,
        observation_builder=ob,
        llm_oracle=oracle,
    )

    # Transition storage
    all_obs = []
    all_actions = []
    all_rewards = []
    all_next_obs = []
    all_dones = []

    total_transitions = 0
    resolved_count = 0
    start_time = time.time()

    training_queries = repo.get_training_queries()
    eval_queries = repo.get_evaluation_queries()
    all_queries = training_queries + eval_queries

    for ep in range(num_episodes):
        # Cycle through all available queries
        query = all_queries[ep % len(all_queries)]
        obs = env.reset(query=query, seed=ep)
        obs_vec = obs.to_numpy()

        category = query.category
        tools_called = []
        step = 0
        first_step = True

        while not obs.done:
            action_id = expert_policy(
                category=category,
                tools_called=tools_called,
                step=step,
                max_steps=env.max_steps,
                query_text=query.query_text,
                first_step=first_step,
            )
            first_step = False

            action = CustomerServiceAction(action_id=action_id)
            next_obs = env.step(action)
            next_obs_vec = next_obs.to_numpy()
            reward = float(next_obs.reward or 0.0)

            # Store transition
            all_obs.append(obs_vec.copy())
            all_actions.append(action_id)
            all_rewards.append(reward)
            all_next_obs.append(next_obs_vec.copy())
            all_dones.append(next_obs.done)

            # Track tool calls
            action_type, action_name = action_registry[action_id]
            if action_type == "tool":
                tools_called.append(action_name)

            obs = next_obs
            obs_vec = next_obs_vec
            step += 1
            total_transitions += 1

        state = env.state
        if state.resolution_status == "resolved":
            resolved_count += 1

        if (ep + 1) % 200 == 0:
            elapsed = time.time() - start_time
            print(
                f"[DAgger] ep={ep+1}/{num_episodes} "
                f"transitions={total_transitions} "
                f"resolved={resolved_count}/{ep+1} "
                f"({resolved_count/(ep+1)*100:.1f}%) "
                f"elapsed={elapsed:.1f}s"
            )

    elapsed = time.time() - start_time
    print(f"\n[DAgger] Harvest complete!")
    print(f"  Episodes:    {num_episodes}")
    print(f"  Transitions: {total_transitions}")
    print(f"  Resolved:    {resolved_count}/{num_episodes} ({resolved_count/num_episodes*100:.1f}%)")
    print(f"  Elapsed:     {elapsed:.1f}s")

    # Save as pickle (same format expected by trainer.load_warm_start)
    data = {
        "observations":      np.array(all_obs, dtype=np.float32),
        "actions":           np.array(all_actions, dtype=np.float32),
        "rewards":           np.array(all_rewards, dtype=np.float32),
        "next_observations": np.array(all_next_obs, dtype=np.float32),
        "dones":             np.array(all_dones, dtype=np.float32),
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(data, f)

    print(f"  Saved to:    {output_path}")
    print(f"  Obs shape:   {data['observations'].shape}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DAgger trajectory harvesting")
    parser.add_argument("--episodes", type=int, default=2000, help="Number of expert episodes")
    parser.add_argument("--output", type=str, default="data/dagger_buffer.pkl", help="Output pickle path")
    args = parser.parse_args()
    harvest(args.episodes, args.output)

