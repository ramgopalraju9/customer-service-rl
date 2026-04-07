"""
ObservationBuilder — constructs CustomerServiceObservation instances from
the internal StateManager snapshot.

No embeddings or numeric encoding. The observation contains structured text
fields readable by any agent (LLM, rule-based, or RL).
"""

from src.core.constants import action_registry
from src.schemas.environment import CustomerServiceObservation
from src.service.environment.state_manager import StateManager


def _build_available_actions():
    """Build the static list of available actions from the registry."""
    return [
        {"id": aid, "type": atype, "name": aname}
        for aid, (atype, aname) in sorted(action_registry.items())
    ]


_AVAILABLE_ACTIONS = _build_available_actions()


class ObservationBuilder:
    """Builds text-based observations from episode state. No episode_manager needed."""

    def build(self, state_manager: StateManager) -> CustomerServiceObservation:
        """Assemble a CustomerServiceObservation from current StateManager state."""

        return CustomerServiceObservation(
            # Query context
            query_text=state_manager.query_text,
            category=state_manager.query_category,
            customer_tier=state_manager.customer_tier,
            urgency=float(state_manager.urgency_score),

            # Episode progress
            step_count=state_manager.step_count,
            max_steps=state_manager.max_steps,

            # Tool history
            tools_invoked=list(state_manager.tools_invoked),
            tool_results=list(state_manager.tool_results),

            # Available actions (static — same every step)
            available_actions=_AVAILABLE_ACTIONS,

            # Error context
            last_action_error=state_manager.last_action_error,
            ids_present=dict(state_manager.ids_present),

            # Resolution state
            resolution_status=state_manager.resolution_status,

            # Inherited openenv fields (set by env after build)
            done=False,
            reward=None,
            metadata={},
        )