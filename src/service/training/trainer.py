"""
Trainer — SAC training loop orchestrator.

Manages the episodic training loop:
  1. Reset environment with a new query.
  2. Agent selects actions; environment returns observations + rewards.
  3. Transitions stored in replay buffer.
  4. Agent updates from sampled batches.
  5. Periodic evaluation and checkpointing.

Writes training metrics to JSON for later analysis.
"""

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

from src import logger
from src.core.constants import (
    sac_batch_size,
    training_total_episodes,
    training_update_frequency,
    training_eval_frequency,
    training_checkpoint_frequency,
    evaluation_num_episodes,
    evaluation_deterministic,
    checkpoints_dir,
    training_metrics_file,
    metrics_dir,
)
from src.schemas.environment import CustomerServiceAction
from src.service.environment.customer_service_env import CustomerServiceEnvironment
from src.service.training.replay_buffer import ReplayBuffer
from src.service.training.sac_agent import SACAgent


class Trainer:
    """
    SAC training orchestrator.

    Args:
        env:            CustomerServiceEnvironment instance.
        agent:          SACAgent instance.
        replay_buffer:  ReplayBuffer instance.
        total_episodes: Total training episodes.
        batch_size:     Batch size for agent updates.
        update_freq:    Agent update every N steps.
        eval_freq:      Evaluate every N episodes.
        checkpoint_freq: Save checkpoint every N episodes.
    """

    def __init__(
        self,
        env: CustomerServiceEnvironment,
        agent: SACAgent,
        replay_buffer: ReplayBuffer,
        total_episodes: int = training_total_episodes,
        batch_size: int = sac_batch_size,
        update_freq: int = training_update_frequency,
        eval_freq: int = training_eval_frequency,
        checkpoint_freq: int = training_checkpoint_frequency,
    ):
        self.env = env
        self.agent = agent
        self.buffer = replay_buffer
        self.total_episodes = total_episodes
        self.batch_size = batch_size
        self.update_freq = update_freq
        self.eval_freq = eval_freq
        self.checkpoint_freq = checkpoint_freq

        self._metrics_history: List[Dict] = []
        self._global_step = 0
        self._should_stop = False

        # Ensure output directories exist
        os.makedirs(checkpoints_dir, exist_ok=True)
        os.makedirs(metrics_dir, exist_ok=True)

    # ── Main training loop ───────────────────────────────────────────────

    def train(self) -> List[Dict]:
        """
        Run the full training loop.

        Returns:
            List of per-episode metric dicts.
        """
        logger.info(
            f"training started: {self.total_episodes} episodes, "
            f"batch={self.batch_size}, eval_freq={self.eval_freq}"
        )
        start_time = time.time()

        for episode in range(self.total_episodes):
            if self._should_stop:
                logger.info(f"training stopped at episode {episode}")
                break

            episode_metrics = self._run_episode(episode)
            self._metrics_history.append(episode_metrics)

            # Periodic evaluation
            if (episode + 1) % self.eval_freq == 0:
                eval_metrics = self.evaluate()
                episode_metrics["eval"] = eval_metrics
                logger.info(
                    f"eval @ episode {episode + 1}: "
                    f"avg_reward={eval_metrics['avg_reward']:.2f}, "
                    f"avg_steps={eval_metrics['avg_steps']:.1f}, "
                    f"resolution_rate={eval_metrics['resolution_rate']:.2%}"
                )

            # Periodic checkpoint
            if (episode + 1) % self.checkpoint_freq == 0:
                path = os.path.join(checkpoints_dir, f"sac_ep{episode + 1}.pt")
                self.agent.save(path)

            # Log progress
            if (episode + 1) % 50 == 0:
                elapsed = time.time() - start_time
                eps_per_sec = (episode + 1) / elapsed
                logger.info(
                    f"episode {episode + 1}/{self.total_episodes} | "
                    f"reward={episode_metrics['episode_reward']:.2f} | "
                    f"steps={episode_metrics['episode_steps']} | "
                    f"buffer={self.buffer.size} | "
                    f"{eps_per_sec:.1f} ep/s"
                )

        # Save final checkpoint and metrics
        self.agent.save(os.path.join(checkpoints_dir, "sac_final.pt"))
        self._save_metrics()

        total_time = time.time() - start_time
        logger.info(
            f"training complete: {len(self._metrics_history)} episodes "
            f"in {total_time:.1f}s"
        )
        return self._metrics_history

    # ── Single episode ───────────────────────────────────────────────────

    def _run_episode(self, episode: int) -> Dict:
        """Run one training episode and return metrics."""
        obs = self.env.reset(seed=episode)
        obs_vec = obs.to_numpy()

        episode_reward = 0.0
        episode_steps = 0
        update_metrics = {}

        while not obs.done:
            # Select action
            action_id = self.agent.select_action(obs_vec, deterministic=False)
            action = CustomerServiceAction(action_id=action_id)

            # Step environment
            next_obs = self.env.step(action)
            next_obs_vec = next_obs.to_numpy()
            reward = next_obs.reward if next_obs.reward is not None else 0.0

            # Store transition
            self.buffer.add(
                obs=obs_vec,
                action=action_id,
                reward=reward,
                next_obs=next_obs_vec,
                done=next_obs.done,
            )

            episode_reward += reward
            episode_steps += 1
            self._global_step += 1

            # Agent update
            if (
                self.buffer.size >= self.batch_size
                and self._global_step % self.update_freq == 0
            ):
                batch = self.buffer.sample(self.batch_size)
                update_metrics = self.agent.update(batch)

            obs = next_obs
            obs_vec = next_obs_vec

        # Get terminal state info
        state = self.env.state
        return {
            "episode": episode,
            "episode_reward": episode_reward,
            "episode_steps": episode_steps,
            "resolution_status": state.resolution_status,
            "query_category": state.query_category,
            "customer_tier": state.customer_tier,
            "tools_used": len(state.tools_invoked_names),
            "oracle_consult_count": state.oracle_consult_count,
            "buffer_size": self.buffer.size,
            "global_step": self._global_step,
            **{f"train_{k}": v for k, v in update_metrics.items()},
        }

    # ── Evaluation ───────────────────────────────────────────────────────

    def evaluate(
        self,
        num_episodes: int = evaluation_num_episodes,
        deterministic: bool = evaluation_deterministic,
    ) -> Dict:
        """
        Run evaluation episodes with deterministic policy.

        Evaluation draws from the *evaluation* query split (never training),
        cycling deterministically through it so results are reproducible.

        Returns:
            dict with avg_reward, avg_steps, resolution_rate, category_breakdown.
        """
        rewards = []
        steps = []
        resolutions = []
        category_results: Dict[str, List[bool]] = {}

        eval_queries = (
            self.env.episode_manager.query_repository.get_evaluation_queries()
        )
        if not eval_queries:
            logger.warning("no evaluation queries available; eval split is empty")

        for ep in range(num_episodes):
            # Cycle through the evaluation split deterministically.
            query = eval_queries[ep % len(eval_queries)] if eval_queries else None
            obs = self.env.reset(query=query)
            obs_vec = obs.to_numpy()
            ep_reward = 0.0
            ep_steps = 0

            while not obs.done:
                action_id = self.agent.select_action(obs_vec, deterministic=deterministic)
                action = CustomerServiceAction(action_id=action_id)
                obs = self.env.step(action)
                obs_vec = obs.to_numpy()
                ep_reward += obs.reward if obs.reward is not None else 0.0
                ep_steps += 1

            state = self.env.state
            resolved = state.resolution_status == "resolved"
            rewards.append(ep_reward)
            steps.append(ep_steps)
            resolutions.append(resolved)

            cat = state.query_category
            if cat not in category_results:
                category_results[cat] = []
            category_results[cat].append(resolved)

        return {
            "avg_reward": float(np.mean(rewards)),
            "avg_steps": float(np.mean(steps)),
            "resolution_rate": float(np.mean(resolutions)),
            "num_episodes": num_episodes,
            "category_breakdown": {
                cat: {
                    "count": len(results),
                    "resolution_rate": float(np.mean(results)),
                }
                for cat, results in category_results.items()
            },
        }

    # ── Warm-start ───────────────────────────────────────────────────────

    def load_warm_start(self, path: str) -> int:
        """
        Pre-fill the replay buffer with LLM-harvested transitions.

        The file format is a pickle containing a dict with numpy arrays
        under keys: observations, actions, rewards, next_observations, dones.
        Produced by scripts/harvest_llm_trajectories.py.

        Without a warm-start, the cold-start policy tends to either spam
        consult_llm (cheap action id it can try) or never discover it at
        all. Seeding the buffer with LLM-led trajectories gives SAC strong
        priors for both the routine tool-chaining behavior AND the
        occasional forced-consult step.

        Returns:
            Number of transitions loaded.
        """
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        obs_arr = data["observations"]
        act_arr = data["actions"]
        rew_arr = data["rewards"]
        nxt_arr = data["next_observations"]
        done_arr = data["dones"]
        n = len(obs_arr)
        for i in range(n):
            self.buffer.add(
                obs=obs_arr[i],
                action=int(act_arr[i]),
                reward=float(rew_arr[i]),
                next_obs=nxt_arr[i],
                done=bool(done_arr[i]),
            )
        logger.info(f"warm-start loaded {n} transitions from {path} into replay buffer")
        return n

    # ── Control ──────────────────────────────────────────────────────────

    def stop(self) -> None:
        """Request graceful training stop after current episode."""
        self._should_stop = True
        logger.info("training stop requested")

    # ── Metrics persistence ──────────────────────────────────────────────

    def _save_metrics(self) -> None:
        """Write training metrics history to JSON."""
        with open(training_metrics_file, "w") as f:
            json.dump(self._metrics_history, f, indent=2, default=str)
        logger.info(f"metrics written to {training_metrics_file}")

    def get_metrics(self) -> List[Dict]:
        """Return a copy of the current metrics history."""
        return list(self._metrics_history)
