#!/usr/bin/env python3
"""
inference.py — RL-CAS inference script using LLM-driven policy.

The LLM (via OpenAI Client) selects every action by reading the structured
text observation and calling decide(). No SAC agent, no embeddings.

STDOUT FORMAT (required by hackathon grader):
    [START] task=<task_name> env=rl-cas model=<model_name>
    [STEP]  step=<n> action=<action_name> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.00> rewards=<r1,r2,...>

Environment variables:
    API_BASE_URL     — LLM proxy base URL (hackathon-injected)
    MODEL_NAME       — model identifier (default: "")
    HF_TOKEN         — HuggingFace / API key (hackathon-injected)
    API_KEY          — alternative API key name
    OPENAI_API_KEY   — fallback for local dev
    EPISODES_PER_TASK — episodes per task type (default: 5)

Runtime target: < 20 min on 2 vCPU / 8GB RAM (5 episodes × 3 tasks = 15 total)
"""


import os
import sys
import json
import time
import logging
from typing import List, Optional
from uuid import uuid4

# ── Configure root logger (debug/info go to stderr; grader reads stdout) ─────
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("inference")

# ── Mandatory environment variables (per hackathon spec) ─────────────────────
# API_KEY: Optional[str] = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
# API_BASE_URL: str = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
# MODEL_NAME: str = os.getenv("MODEL_NAME", "")
# EPISODES_PER_TASK: int = int(os.getenv("EPISODES_PER_TASK", "5"))
# BENCHMARK: str = "rl-cas"

sys.path.insert(0, os.path.dirname(__file__))

from src.core.constants import BENCHMARK
from src.core.constants import EPISODES_PER_TASK
from src.core.constants import API_KEY
from src.core.constants import API_BASE_URL
from src.core.constants import MODEL_NAME
from src.core.constants import task_score_epsilon_min, task_score_epsilon_max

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


# ── Mandatory stdout log helpers (exact format per hackathon spec) ────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = "true" if done else "false"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    success_val = "true" if success else "false"
    print(f"[END] success={success_val} steps={steps} score={score:.2f} rewards={rewards_str}", flush=True)


# ── LLM engine (uses hackathon proxy) ────────────────────────────────────────

_llm_engine = None  # module-level; initialised in main()


def _make_llm_engine():
    """
    Create an OpenAIDecisionEngine using the hackathon-injected API_BASE_URL
    and API key. Returns None if no key is available.
    Uses openai.OpenAI client as required by the hackathon spec.
    """
    if not API_KEY:
        logger.warning("No API key found (HF_TOKEN / API_KEY / OPENAI_API_KEY); LLM engine unavailable")
        return None
    try:
        from src.service.orchestration.openai_engine import OpenAIDecisionEngine
        engine = OpenAIDecisionEngine(
            api_key=API_KEY,
            base_url=API_BASE_URL,
            model=MODEL_NAME,
        )
        logger.info(f"LLM engine ready (base_url={API_BASE_URL}, model={MODEL_NAME})")
        return engine
    except Exception as exc:
        logger.warning(f"Failed to create LLM engine: {exc}")
        return None


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(
    env: CustomerServiceEnvironment,
    task_name: str,
    query: Optional[QueryData] = None,
    episode_id: Optional[str] = None,
) -> dict:
    """
    Run one full episode. The LLM decides every action via decide().
    Emits [START], [STEP]…, [END] to stdout per the hackathon spec.
    [END] is always emitted, even on exception.
    """
    eid = episode_id or str(uuid4())
    rewards: List[float] = []
    steps_taken = 0
    success = False
    score = 0.0

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env.reset(episode_id=eid, query=query)
        done = False
        step = 0

        while not done:
            # LLM selects the next action by reading the current state
            error_str: Optional[str] = None
            action_id = 7  # fallback: resolve_query

            if _llm_engine is not None:
                try:
                    decision = _llm_engine.decide(env.state)
                    action_id = int(decision.get("action_id", 7))
                    # Never let LLM pick consult_llm (action 12) — it IS the agent
                    if action_id == 12:
                        action_id = 7
                except Exception as exc:
                    error_str = str(exc)
                    logger.warning(f"LLM decide failed: {exc}; using resolve_query")

            action = CustomerServiceAction(action_id=action_id)
            obs = env.step(action)

            _, action_name = action_registry[action_id]
            reward = float(obs.reward or 0.0)
            done = bool(obs.done)
            step += 1
            steps_taken = step
            rewards.append(reward)

            # Capture error from observation if present
            if obs.last_action_error and not error_str:
                error_str = obs.last_action_error

            log_step(step=step, action=action_name, reward=reward, done=done, error=error_str)

        final_state = env.state
        resolution_status = final_state.resolution_status
        success = resolution_status in ("resolved", "escalated")

    except Exception as exc:
        logger.error(f"Episode {eid} failed: {exc}")
        success = False
    finally:
        # [END] always emitted (even on exception)
        # Score clamped to epsilon bounds to stay strictly in (0, 1)
        if rewards:
            raw_score = sum(rewards) / max(abs(sum(rewards)), 1.0)
            score = max(task_score_epsilon_min, min(task_score_epsilon_max, raw_score))
        else:
            score = 0.5  # Middle value when no rewards collected
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {
        "episode_id": eid,
        "steps": steps_taken,
        "rewards": rewards,
        "score": score,
        "success": success,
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
    matching_queries = [
        q for q in repo.get_evaluation_queries()
        if q.category in target_categories
    ]

    scores = []
    trajectory_results = []

    for i in range(n_episodes):
        query = matching_queries[i % len(matching_queries)] if matching_queries else repo.sample_random_query()

        # Run the episode (emits [START]/[STEP]/[END] to stdout)
        result = run_episode(env, task_name=task_name, query=query)

        # Score via the task grader (for the summary)
        final_state = None
        try:
            final_state = env.state
        except Exception:
            pass

        required_tools = (final_state.required_tools if final_state else []) or []
        query_category = query.category

        # Build trajectory from env step metadata
        trajectory: List[TrajectoryStep] = []
        if final_state:
            for tr in final_state.tool_results:
                trajectory.append(TrajectoryStep(
                    action_name=tr.get("tool", ""),
                    action_type="tool",
                    reward=0.0,
                    step=tr.get("step", 0),
                ))
            if final_state.resolution_status in ("resolved", "escalated", "routed"):
                trajectory.append(TrajectoryStep(
                    action_name=final_state.escalation_reason or "resolve_query",
                    action_type="terminal",
                    reward=0.0,
                    step=final_state.step_count,
                ))

        grader_score = grader.score_trajectory(
            steps=trajectory,
            required_tools=required_tools,
            query_category=query_category,
        )
        scores.append(grader_score)
        logger.info(
            f"[TASK] task={task_name} episode={i+1}/{n_episodes} "
            f"grader_score={round(grader_score, 4)} category={query_category}"
        )

    avg = sum(scores) / len(scores) if scores else 0.0
    return {"task": task_name, "scores": scores, "average": round(avg, 4)}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global _llm_engine

    _llm_engine = _make_llm_engine()

    logger.info("=" * 60)
    logger.info("RL-CAS Inference (LLM-primary agent)")
    logger.info(f"Model:            {MODEL_NAME}")
    logger.info(f"API base URL:     {API_BASE_URL}")
    logger.info(f"LLM engine:       {'active' if _llm_engine else 'UNAVAILABLE'}")
    logger.info(f"Episodes per task: {EPISODES_PER_TASK}")
    logger.info("=" * 60)

    # Build environment (no embeddings, no SAC checkpoint)
    repo = QueryRepository()
    em = EpisodeManager(query_repository=repo)
    ob = ObservationBuilder()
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

    # Machine-readable JSON summary (for CI / grader)
    summary = {
        "tasks": task_results,
        "aggregate_score": round(aggregate, 4),
        "elapsed_seconds": round(elapsed, 1),
    }
    print("\n[SUMMARY_JSON]", json.dumps(summary), flush=True)

    return 0 if aggregate >= 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())