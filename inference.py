#!/usr/bin/env python3
"""
inference.py — RL-CAS inference script using trained SAC agent.

Loads the trained SAC checkpoint and runs deterministic policy inference
against all three task types, reporting per-task and aggregate hackathon scores.

Falls back to a rule-based baseline if no checkpoint is found.

Structured log format (required by hackathon grader):
    [START] episode_id=... query=... category=... tier=...
    [STEP]  episode_id=... step=1 action=invoke_order_service reward=0.45
    [STEP]  episode_id=... step=2 action=resolve_query reward=0.92
    [END]   episode_id=... status=resolved total_reward=0.92 steps=2

Environment variables:
    API_BASE_URL         — OpenAI-compatible LLM base URL (optional; falls back to stub)
    MODEL_NAME           — LLM model name (default: gpt-4o-mini)
    HF_TOKEN             — HuggingFace token for gated model access (optional)
    OPENAI_API_KEY       — Required if embeddings not pre-cached
    SAC_CHECKPOINT_PATH  — Path to trained SAC checkpoint (default: checkpoints/sac_final.pt)

Runtime target: < 20 min on 2 vCPU / 8GB RAM (5 episodes per task type = 15 total)
"""

import os
import sys
import json
import time
import logging
from typing import Optional
from uuid import uuid4

# ── Configure root logger to stdout (grader reads stdout) ────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("inference")

# ── Environment setup ────────────────────────────────────────────────────────
API_BASE_URL: Optional[str] = os.getenv("API_BASE_URL")
MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN: Optional[str] = os.getenv("HF_TOKEN")
EPISODES_PER_TASK: int = int(os.getenv("EPISODES_PER_TASK", "5"))
SAC_CHECKPOINT_PATH: str = os.getenv("SAC_CHECKPOINT_PATH", "checkpoints/sac_final.pt")

sys.path.insert(0, os.path.dirname(__file__))

from src.core.constants import action_registry
from src.service.data.query_repository import QueryRepository
from src.service.environment.customer_service_env import CustomerServiceEnvironment
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.llm_oracle import StubOracle
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator
from src.service.environment.task_graders import (
    SingleToolResolveGrader,
    MultiToolResolveGrader,
    TriageAndEscalateGrader,
    TrajectoryStep,
)
from src.service.business_tools import create_default_tool_executor
from src.schemas.environment import CustomerServiceAction
from src.schemas.query import QueryData


# ── Optional: OpenAI-compatible LLM client ───────────────────────────────────

def _make_llm_client():
    """Return an OpenAI-compatible client if API_BASE_URL is set, else None."""
    if not API_BASE_URL:
        return None
    try:
        from openai import OpenAI
        headers = {}
        if HF_TOKEN:
            headers["Authorization"] = f"Bearer {HF_TOKEN}"
        return OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN or "EMPTY", default_headers=headers)
    except ImportError:
        logger.warning("openai package not installed; LLM client unavailable")
        return None


# ── Load trained SAC agent ────────────────────────────────────────────────────

_sac_agent = None  # module-level; loaded once in main()


def _load_sac_agent(checkpoint_path: str):
    """Load SAC agent from checkpoint. Returns None if checkpoint not found."""
    if not os.path.exists(checkpoint_path):
        logger.warning(f"SAC checkpoint not found at {checkpoint_path}")
        return None
    from src.service.training.sac_agent import SACAgent
    agent = SACAgent.from_checkpoint(checkpoint_path)
    logger.info(f"SAC agent loaded from {checkpoint_path} (device={agent.device})")
    return agent


# ── Rule-based fallback agent ─────────────────────────────────────────────────

# Category → preferred tool sequence for the fallback baseline policy.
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

_NAME_TO_ID = {name: aid for aid, (_, name) in action_registry.items()}


def _baseline_policy(category: str, tools_called: list, step: int, max_steps: int) -> int:
    """Rule-based fallback: call required tools in order, then resolve."""
    preferred_tools = _CATEGORY_TOOL_SEQ.get(category, ["invoke_knowledge_base"])
    remaining_tools = [t for t in preferred_tools if t not in tools_called]
    if step >= max_steps - 1:
        if category == "complex":
            return _NAME_TO_ID["escalate_to_human_agent"]
        return _NAME_TO_ID["resolve_query"]
    if remaining_tools:
        return _NAME_TO_ID[remaining_tools[0]]
    if category == "complex":
        return _NAME_TO_ID["escalate_to_human_agent"]
    return _NAME_TO_ID["resolve_query"]


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(
    env: CustomerServiceEnvironment,
    query: Optional[QueryData] = None,
    episode_id: Optional[str] = None,
) -> dict:
    """
    Run one full episode using the trained SAC agent (deterministic).
    Falls back to rule-based baseline if SAC agent is not loaded.
    Returns a dict with episode metadata and trajectory steps.
    """
    eid = episode_id or str(uuid4())
    obs = env.reset(episode_id=eid, query=query)

    state = env.state
    category = state.query_category
    tools_called = []
    trajectory = []
    total_reward = 0.0
    step = 0
    max_steps = env.max_steps
    done = False

    # Convert initial observation to numpy for SAC
    obs_vec = obs.to_numpy() if _sac_agent is not None else None

    while not done:
        if _sac_agent is not None:
            # ── Trained SAC policy (deterministic greedy) ──
            action_id = _sac_agent.select_action(obs_vec, deterministic=True)
        else:
            # ── Rule-based fallback ──
            action_id = _baseline_policy(category, tools_called, step, max_steps)

        action = CustomerServiceAction(action_id=action_id)
        obs = env.step(action)

        _, action_name = action_registry[action_id]
        action_type = action_registry[action_id][0]
        reward = float(obs.reward or 0.0)
        total_reward += reward
        step += 1

        # Update observation vector for next SAC step
        if _sac_agent is not None:
            obs_vec = obs.to_numpy()

        trajectory.append(TrajectoryStep(
            action_name=action_name,
            action_type=action_type,
            reward=reward,
            step=step,
        ))

        if action_type == "tool":
            tools_called.append(action_name)

        done = obs.done

    final_state = env.state
    return {
        "episode_id": eid,
        "category": category,
        "status": final_state.resolution_status,
        "steps": step,
        "total_reward": total_reward,
        "tools_called": tools_called,
        "required_tools": final_state.required_tools,
        "trajectory": trajectory,
    }


# ── Task runners ──────────────────────────────────────────────────────────────

def run_task(
    env: CustomerServiceEnvironment,
    repo: QueryRepository,
    task_name: str,
    grader,
    target_categories: list,
    n_episodes: int = EPISODES_PER_TASK,
) -> dict:
    """Run n_episodes of a specific task type and return aggregated grader scores."""
    # Collect ALL matching eval queries and rotate through them
    matching_queries = [
        q for q in repo.get_evaluation_queries()
        if q.category in target_categories
    ]
    scores = []
    for i in range(n_episodes):
        if matching_queries:
            query = matching_queries[i % len(matching_queries)]
        else:
            query = repo.sample_random_query()

        result = run_episode(env, query=query)
        score = grader.score_trajectory(
            steps=result["trajectory"],
            required_tools=result["required_tools"],
            query_category=result["category"],
        )
        scores.append(score)
        logger.info(
            f"[TASK]  task={task_name} episode={i+1}/{n_episodes} "
            f"score={round(score, 4)} category={result['category']}"
        )

    avg = sum(scores) / len(scores) if scores else 0.0
    return {"task": task_name, "scores": scores, "average": round(avg, 4)}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global _sac_agent

    # ── Load trained SAC agent ───────────────────────────────────────────────
    _sac_agent = _load_sac_agent(SAC_CHECKPOINT_PATH)
    policy_mode = "SAC (trained)" if _sac_agent is not None else "rule-based fallback"

    logger.info("=" * 60)
    logger.info("RL-CAS Inference")
    logger.info(f"Policy:           {policy_mode}")
    if _sac_agent is not None:
        logger.info(f"Checkpoint:       {SAC_CHECKPOINT_PATH}")
        logger.info(f"Device:           {_sac_agent.device}")
    logger.info(f"Episodes per task: {EPISODES_PER_TASK}")
    logger.info(f"LLM client: {'enabled (' + MODEL_NAME + ')' if API_BASE_URL else 'stub'}")
    logger.info("=" * 60)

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

    # Optional LLM client (not used by SAC policy but available for extensions)
    _llm = _make_llm_client()

    task_results = []
    start_time = time.time()

    # ── Easy: single-tool queries ──
    easy = run_task(
        env, repo,
        task_name="single_tool_resolve",
        grader=SingleToolResolveGrader(),
        target_categories=["order_status", "shipping"],
        n_episodes=EPISODES_PER_TASK,
    )
    task_results.append(easy)

    # ── Medium: multi-tool queries ──
    medium = run_task(
        env, repo,
        task_name="multi_tool_resolve",
        grader=MultiToolResolveGrader(),
        target_categories=["refund", "account"],
        n_episodes=EPISODES_PER_TASK,
    )
    task_results.append(medium)

    # ── Hard: triage & escalate ──
    hard = run_task(
        env, repo,
        task_name="triage_and_escalate",
        grader=TriageAndEscalateGrader(),
        target_categories=["complex", "auth"],
        n_episodes=EPISODES_PER_TASK,
    )
    task_results.append(hard)

    elapsed = time.time() - start_time

    # ── Summary ──────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 60)
    all_scores = []
    for r in task_results:
        logger.info(
            f"  {r['task']:30s}  avg={r['average']:.4f}  "
            f"scores={[round(s, 3) for s in r['scores']]}"
        )
        all_scores.extend(r["scores"])

    aggregate = sum(all_scores) / len(all_scores) if all_scores else 0.0
    logger.info(f"  {'AGGREGATE':30s}  avg={aggregate:.4f}")
    logger.info(f"  Elapsed: {elapsed:.1f}s")
    logger.info("=" * 60)

    # Machine-readable JSON summary to stdout (for CI / grader)
    summary = {
        "tasks": task_results,
        "aggregate_score": round(aggregate, 4),
        "elapsed_seconds": round(elapsed, 1),
    }
    print("\n[SUMMARY_JSON]", json.dumps(summary))

    return 0 if aggregate >= 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
