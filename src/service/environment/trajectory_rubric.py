"""
Trajectory rubric — normalised [0.0, 1.0] scoring for hackathon evaluation.

The raw reward system (SAC training) is left completely unchanged. This
module provides a thin wrapper that maps task_grader scores to the official
hackathon format while keeping the training pipeline agnostic.

Usage (hackathon evaluator):
    rubric = TrajectoryRubric(task_name="single_tool_resolve")
    score = rubric.score_trajectory(steps, required_tools, category)

Usage (training):
    # No change — raw rewards from reward_calculator.py are unchanged.
"""

from __future__ import annotations

from typing import List, Optional

from src.core.constants import task_score_epsilon_min, task_score_epsilon_max
from src.service.environment.task_graders import (
    BaseGrader,
    TrajectoryStep,
    get_grader,
    GRADER_REGISTRY,
)


class TrajectoryRubric:
    """
    Hackathon-mode trajectory evaluator.

    Wraps a task grader to produce a single normalised float in [0.0, 1.0].
    Multiple episodes can be scored and aggregated via aggregate().

    Args:
        task_name: One of 'single_tool_resolve', 'multi_tool_resolve',
                   'triage_and_escalate'.
    """

    def __init__(self, task_name: str):
        if task_name not in GRADER_REGISTRY:
            raise ValueError(
                f"Unknown task '{task_name}'. Available: {list(GRADER_REGISTRY)}"
            )
        self.task_name = task_name
        self._grader: BaseGrader = get_grader(task_name)
        self._scores: List[float] = []

    def score_trajectory(
        self,
        steps: List[TrajectoryStep],
        required_tools: Optional[List[str]] = None,
        query_category: Optional[str] = None,
    ) -> float:
        """
        Score one episode trajectory and cache it for aggregate().

        Returns:
            Normalised float in [0.0, 1.0].
        """
        score = self._grader.score_trajectory(
            steps=steps,
            required_tools=required_tools,
            query_category=query_category,
        )
        self._scores.append(score)
        return score

    def aggregate(self) -> float:
        """Return mean score across all scored trajectories."""
        if not self._scores:
            # Return middle value instead of 0.0 to stay strictly in (0, 1)
            return 0.5
        mean_score = sum(self._scores) / len(self._scores)
        # Ensure mean is clamped to epsilon bounds
        mean_score = max(mean_score, task_score_epsilon_min)
        mean_score = min(mean_score, task_score_epsilon_max)
        return round(mean_score, 4)

    def reset(self) -> None:
        """Clear accumulated scores (use between evaluation runs)."""
        self._scores.clear()

    @property
    def scores(self) -> List[float]:
        return list(self._scores)

    # ── Convenience: score a raw reward as a pass/fail normalised signal ───

    @staticmethod
    def normalize_raw_reward(raw: float, min_r: float = -8.0, max_r: float = 30.0) -> float:
        """
        Map a raw training reward to (0.0, 1.0) via min-max normalization.

        Used ONLY for logging/reporting — SAC training uses the raw values.
        Scores are clamped strictly between epsilon_min and epsilon_max.

        Args:
            raw:   Raw reward from reward_calculator.py.
            min_r: Minimum possible raw reward (reward_wrong_escalation).
            max_r: Maximum possible raw reward (full success + speed + efficiency).

        Returns:
            Value strictly in (0.0, 1.0) → [epsilon_min, epsilon_max].
        """
        if max_r <= min_r:
            return 0.5  # Middle value if range is invalid
        normalized = (raw - min_r) / (max_r - min_r)
        # Clamp to epsilon bounds instead of [0.0, 1.0]
        normalized = max(task_score_epsilon_min, min(task_score_epsilon_max, normalized))
        return round(normalized, 4)
