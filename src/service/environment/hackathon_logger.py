"""
hackathon_logger — structured [START]/[STEP]/[END] log emitter.

The Meta PyTorch OpenEnv hackathon grader parses stdout for lines of the form

    [START] key=value ...
    [STEP]  key=value ...
    [END]   key=value ...

Any deviation (missing marker, extra whitespace, malformed key=value pairs)
causes the episode to fail grading. This module is the single source of truth
for that format — every place in the environment that needs to emit one of
these lines should call the helpers here, not format the string directly.
"""

from typing import Any, Dict

from src import logger


def _fmt_pairs(pairs: Dict[str, Any]) -> str:
    """Render a dict as space-separated key=value with JSON-safe quoting on strings."""
    parts = []
    for k, v in pairs.items():
        if isinstance(v, str):
            # Escape embedded double quotes; strip newlines so a single event
            # is always a single line.
            cleaned = v.replace('"', "'").replace("\n", " ").replace("\r", " ")
            parts.append(f'{k}="{cleaned}"')
        elif isinstance(v, bool):
            parts.append(f"{k}={'true' if v else 'false'}")
        elif v is None:
            parts.append(f"{k}=null")
        else:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def log_start(episode_id: str, query_text: str, customer_tier: str, category: str) -> None:
    """Emit the [START] marker for a new episode."""
    line = "[START] " + _fmt_pairs({
        "episode_id": episode_id,
        "query": query_text,
        "tier": customer_tier,
        "category": category,
    })
    logger.info(line)


def log_step(
    episode_id: str,
    step: int,
    action_id: int,
    action_name: str,
    action_type: str,
    reward: float,
    oracle_consulted: bool,
) -> None:
    """Emit a [STEP] marker for a single environment step."""
    line = "[STEP] " + _fmt_pairs({
        "episode_id": episode_id,
        "step": step,
        "action_id": action_id,
        "action_name": action_name,
        "action_type": action_type,
        "reward": round(float(reward), 4),
        "oracle_consulted": oracle_consulted,
    })
    logger.info(line)


def log_end(
    episode_id: str,
    status: str,
    total_reward: float,
    steps: int,
    oracle_calls: int,
) -> None:
    """Emit the [END] marker for a finished episode."""
    line = "[END] " + _fmt_pairs({
        "episode_id": episode_id,
        "status": status,
        "total_reward": round(float(total_reward), 4),
        "steps": steps,
        "oracle_calls": oracle_calls,
    })
    logger.info(line)
