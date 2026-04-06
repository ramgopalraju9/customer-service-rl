"""
RewardCalculator — 9-signal reward for the customer service environment.

Signals (weights sourced from src.core.constants):
  1. Resolution success / failure     (terminal: resolve_query)
  2. Efficiency bonus                  (terminal: steps saved vs max)
  3. Redundancy penalty                (every step: duplicate tool calls)
  4. Sentiment                         (terminal: derived from success)
  5. Escalation correctness            (terminal: escalate_to_human_agent)
  6. Speed bonus                       (terminal: resolved in <= threshold)
  7. Step penalty                      (every step: flat negative)
  8. Oracle consult cost               (meta: consult_llm selected)
  9. Irrelevant tool penalty           (every step: tool doesn't match intent)
 10. Tool failure penalty              (every step: tool returned success=false)
"""

from typing import List

from src import logger
from src.core.constants import (
    reward_resolution_success,
    reward_resolution_failure,
    reward_efficiency_weight,
    reward_redundant_tool_penalty,
    reward_sentiment_positive,
    reward_sentiment_negative,
    reward_correct_escalation,
    reward_wrong_escalation,
    reward_speed_bonus,
    reward_speed_threshold,
    reward_step_penalty,
    reward_oracle_consult_cost,
    reward_irrelevant_tool_penalty,
    reward_tool_failure_penalty,
    category_allowed_tools,
    action_registry,
)
from src.service.environment.state_manager import StateManager


class RewardCalculator:
    """Computes per-step reward from episode state."""

    def compute(
        self,
        state_manager: StateManager,
        action_name: str,
        terminated: bool,
        truncated: bool,
    ) -> float:
        """
        Compute reward for the current step.

        Args:
            state_manager: Current episode state.
            action_name:   Name of the action taken this step.
            terminated:    True if the episode ended via a terminal action.
            truncated:     True if the episode hit max_steps.

        Returns:
            Scalar float reward.
        """
        reward = 0.0

        # (7) Flat step penalty — applied every step
        reward += reward_step_penalty

        # (8) Oracle consult cost — the policy paid for an LLM delegation
        # this step. Tuned so ambiguous queries can still win via correct
        # advice, but routine queries are strictly better off self-serving.
        if action_name == "consult_llm":
            reward += reward_oracle_consult_cost

        # (1,2,4,5,6) Terminal rewards
        if terminated:
            reward += self._compute_terminal_reward(state_manager, action_name)

        # Truncation counts as resolution failure
        if truncated and not terminated:
            reward += reward_resolution_failure

        # (3) Redundancy penalty — charged only on the step it is introduced.
        if self._introduces_redundancy(state_manager.tools_invoked, action_name):
            reward += reward_redundant_tool_penalty

        # (9) Irrelevant tool penalty — the agent called a tool that doesn't
        # match the query's intent category. This is the primary signal that
        # teaches the agent NOT to call refund_service on order_status queries.
        if self._is_irrelevant_tool(state_manager.query_category, action_name):
            reward += reward_irrelevant_tool_penalty

        # (10) Tool failure penalty — the tool returned success=false (missing
        # ID, wrong context, etc.). Teaches the agent that failed calls waste
        # steps and should be avoided.
        if state_manager.last_tool_failed:
            reward += reward_tool_failure_penalty

        state_manager.add_reward(reward)
        logger.debug(
            f"reward={reward:.3f} action={action_name} "
            f"terminated={terminated} truncated={truncated}"
        )
        return reward

    # ── Terminal reward breakdown ───────────────────────────────────────

    def _compute_terminal_reward(
        self,
        state_manager: StateManager,
        action_name: str,
    ) -> float:
        reward = 0.0

        if action_name == "resolve_query":
            required_all_called = all(
                tool in state_manager.tools_invoked
                for tool in state_manager.required_tools
            )
            if required_all_called:
                reward += reward_resolution_success
                if state_manager.step_count <= reward_speed_threshold:
                    reward += reward_speed_bonus
                steps_saved = max(
                    0, state_manager.max_steps - state_manager.step_count
                )
                reward += steps_saved * reward_efficiency_weight
                reward += reward_sentiment_positive
            else:
                reward += reward_resolution_failure
                reward += reward_sentiment_negative

        elif action_name == "escalate_to_human_agent":
            # Escalation is considered correct for 'complex' queries.
            if state_manager.query_category == "complex":
                reward += reward_correct_escalation
            else:
                reward += reward_wrong_escalation

        # Routing terminals (billing / tech support / request info) are
        # neutral by design — no additional reward.
        return reward

    @staticmethod
    def _is_irrelevant_tool(query_category: str, action_name: str) -> bool:
        """True if the action is a tool call not in the allowed set for this category."""
        # Only applies to tool actions (0-6)
        tool_actions = {name for _, name in action_registry.values() if _ == "tool"}
        if action_name not in tool_actions:
            return False
        allowed = category_allowed_tools.get(query_category)
        if allowed is None:
            return False  # unknown category — don't penalize
        return action_name not in allowed

    @staticmethod
    def _introduces_redundancy(tools_invoked: List[str], action_name: str) -> bool:
        """True iff this step's action is a repeat of a previously invoked tool."""
        if not tools_invoked:
            return False
        # tools_invoked already contains the current action (env.step records
        # the invocation before reward is computed). A duplicate exists if it
        # appears more than once in the list.
        return tools_invoked.count(action_name) > 1
