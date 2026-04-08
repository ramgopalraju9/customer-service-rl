"""
Task graders for the RL-CAS hackathon submission.

Implements three difficulty tiers with normalized [0.0, 1.0] scoring:
  - SingleToolResolveGrader  (Easy)
  - MultiToolResolveGrader   (Medium)
  - TriageAndEscalateGrader  (Hard)

Usage:
    grader = SingleToolResolveGrader()
    score = grader.score_trajectory(trajectory)   # float in [0.0, 1.0]

A trajectory is a list of step dicts:
    {
        "action_name": str,
        "action_type": str,   # "tool" | "terminal" | "meta"
        "reward":      float,
        "step":        int,
    }

The graders are also used by inference.py to evaluate baseline agent runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from src.core.constants import task_score_epsilon_min, task_score_epsilon_max


# ── Trajectory step type ─────────────────────────────────────────────────────

@dataclass
class TrajectoryStep:
    action_name: str
    action_type: str   # "tool" | "terminal" | "meta"
    reward: float
    step: int


def steps_from_metadata_list(meta_list: list) -> List[TrajectoryStep]:
    """Convert a list of step metadata dicts (from env.step obs.metadata) into steps."""
    return [
        TrajectoryStep(
            action_name=m.get("action_name", ""),
            action_type=m.get("action_type", ""),
            reward=float(m.get("reward", 0.0)),
            step=int(m.get("step", i)),
        )
        for i, m in enumerate(meta_list)
    ]


# ── Base grader ──────────────────────────────────────────────────────────────

class BaseGrader:
    """Abstract base: all graders must implement score_trajectory()."""

    difficulty: str = "unknown"
    task_name: str = "base_task"

    def score_trajectory(
        self,
        steps: List[TrajectoryStep],
        required_tools: Optional[List[str]] = None,
        query_category: Optional[str] = None,
    ) -> float:
        """Score a completed episode trajectory. Returns float in [0.0, 1.0]."""
        raise NotImplementedError

    # -- helpers --

    @staticmethod
    def _tools_called(steps: List[TrajectoryStep]) -> List[str]:
        return [s.action_name for s in steps if s.action_type == "tool"]

    @staticmethod
    def _terminal_action(steps: List[TrajectoryStep]) -> Optional[str]:
        for s in steps:
            if s.action_type == "terminal":
                return s.action_name
        return None

    @staticmethod
    def _step_count(steps: List[TrajectoryStep]) -> int:
        return len(steps)


# ── Easy ─────────────────────────────────────────────────────────────────────

class SingleToolResolveGrader(BaseGrader):
    """
    Easy — single-tool queries (order_status, shipping).

    Scoring:
      1.0  — correct tool called AND terminal == resolve_query
      0.5  — resolve_query without correct tool (partial credit)
      0.0  — any other outcome
    """

    difficulty = "easy"
    task_name = "single_tool_resolve"

    def score_trajectory(
        self,
        steps: List[TrajectoryStep],
        required_tools: Optional[List[str]] = None,
        query_category: Optional[str] = None,
    ) -> float:
        tools_called = set(self._tools_called(steps))
        terminal = self._terminal_action(steps)

        required = set(required_tools or [])
        correct_tool_called = bool(required and required.issubset(tools_called))
        resolved = terminal == "resolve_query"

        if correct_tool_called and resolved:
            # Perfect score: clamp to epsilon_max to stay strictly < 1.0
            return task_score_epsilon_max
        if resolved:
            # Partial credit: middle ground
            return 0.5
        # Failure: clamp to epsilon_min to stay strictly > 0.0
        return task_score_epsilon_min


# ── Medium ────────────────────────────────────────────────────────────────────

class MultiToolResolveGrader(BaseGrader):
    """
    Medium — queries requiring 2–3 tools in correct order (refund, complex account).

    Scoring (proportional, sums to 1.0):
      • Per required tool correctly called: (1.0 - 0.34) / n_tools each
      • Final resolve_query terminal: +0.34 bonus
      • Capped at 1.0
    """

    difficulty = "medium"
    task_name = "multi_tool_resolve"

    RESOLVE_BONUS = 0.34

    def score_trajectory(
        self,
        steps: List[TrajectoryStep],
        required_tools: Optional[List[str]] = None,
        query_category: Optional[str] = None,
    ) -> float:
        tools_called = set(self._tools_called(steps))
        terminal = self._terminal_action(steps)
        required = list(required_tools or [])

        if not required:
            # No required tools specified — fall back to easy grader logic
            return task_score_epsilon_max if terminal == "resolve_query" else task_score_epsilon_min

        n = len(required)
        tool_weight = (1.0 - self.RESOLVE_BONUS) / n

        score = 0.0
        for tool in required:
            if tool in tools_called:
                score += tool_weight

        if terminal == "resolve_query":
            score += self.RESOLVE_BONUS

        # Clamp to strictly between epsilon_min and epsilon_max
        score = min(score, task_score_epsilon_max)
        score = max(score, task_score_epsilon_min)
        return round(score, 4)


# ── Hard ──────────────────────────────────────────────────────────────────────

class TriageAndEscalateGrader(BaseGrader):
    """
    Hard — ambiguous queries requiring tool investigation + correct escalation/routing.

    Scoring breakdown (sums to 1.0):
      0.4 — correct tools used (required tools subset of called tools)
      0.3 — correct terminal action (escalate for 'complex'; route/resolve otherwise)
      0.3 — efficiency (inverse of wasted steps; scaled to [0, 0.3])
    """

    difficulty = "hard"
    task_name = "triage_and_escalate"

    TOOL_WEIGHT = 0.4
    TERMINAL_WEIGHT = 0.3
    EFFICIENCY_WEIGHT = 0.3
    MAX_EFFICIENT_STEPS = 8   # steps at or below this = full efficiency credit

    def score_trajectory(
        self,
        steps: List[TrajectoryStep],
        required_tools: Optional[List[str]] = None,
        query_category: Optional[str] = None,
    ) -> float:
        tools_called = set(self._tools_called(steps))
        terminal = self._terminal_action(steps)
        required = set(required_tools or [])
        n_steps = self._step_count(steps)

        # Tool score
        if required:
            matched = len(required & tools_called)
            tool_score = self.TOOL_WEIGHT * (matched / len(required))
        else:
            tool_score = self.TOOL_WEIGHT  # no required tools = full credit

        # Terminal action score
        if query_category == "complex":
            correct_terminal = terminal == "escalate_to_human_agent"
        else:
            # All non-complex categories (including auth, account) should
            # resolve after gathering required tool data.
            correct_terminal = terminal == "resolve_query"
        terminal_score = self.TERMINAL_WEIGHT if correct_terminal else 0.0

        # Efficiency score — reward brevity
        if n_steps <= self.MAX_EFFICIENT_STEPS:
            efficiency_score = self.EFFICIENCY_WEIGHT
        else:
            efficiency_score = self.EFFICIENCY_WEIGHT * max(
                0.0, 1.0 - (n_steps - self.MAX_EFFICIENT_STEPS) / self.MAX_EFFICIENT_STEPS
            )

        total = tool_score + terminal_score + efficiency_score
        # Clamp to strictly between epsilon_min and epsilon_max
        total = min(total, task_score_epsilon_max)
        total = max(total, task_score_epsilon_min)
        return round(total, 4)


# ── Registry ─────────────────────────────────────────────────────────────────

GRADER_REGISTRY = {
    "single_tool_resolve": SingleToolResolveGrader,
    "multi_tool_resolve": MultiToolResolveGrader,
    "triage_and_escalate": TriageAndEscalateGrader,
}

DIFFICULTY_TO_GRADER = {
    "easy": SingleToolResolveGrader,
    "medium": MultiToolResolveGrader,
    "hard": TriageAndEscalateGrader,
}


def get_grader(task_name: str) -> BaseGrader:
    """Return an instantiated grader by task name."""
    cls = GRADER_REGISTRY.get(task_name)
    if cls is None:
        raise ValueError(
            f"Unknown task '{task_name}'. Available: {list(GRADER_REGISTRY)}"
        )
    return cls()
