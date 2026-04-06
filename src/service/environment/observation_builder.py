"""
ObservationBuilder — constructs CustomerServiceObservation instances from
the internal StateManager snapshot.
"""

from src.core.constants import (
    customer_tier_encoding,
    obs_oracle_advice_dim,
    obs_tools_invoked_dim,
    tool_name_to_index,
    obs_last_tool_failed_dim,
)
from src.schemas.environment import CustomerServiceObservation
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.state_manager import StateManager


class ObservationBuilder:
    """Builds observation vectors from episode state."""

    def __init__(self, episode_manager: EpisodeManager):
        self.episode_manager = episode_manager

    def build(self, state_manager: StateManager) -> CustomerServiceObservation:
        """Assemble a full CustomerServiceObservation from current state."""
        # 1. Query embedding (64-dim TF-IDF, padded if necessary)
        query_embedding = self.episode_manager.encode_query(
            state_manager.query_text
        ).tolist()

        # 2. Tools invoked binary vector (7-dim)
        tools_invoked_vec = [0.0] * obs_tools_invoked_dim
        for tool_name in state_manager.tools_invoked:
            idx = tool_name_to_index.get(tool_name)
            if idx is not None:
                tools_invoked_vec[idx] = 1.0

        # 3. Normalised step number
        step_number = (
            min(state_manager.step_count / state_manager.max_steps, 1.0)
            if state_manager.max_steps > 0
            else 0.0
        )

        # 4. Urgency (already normalised on QueryData)
        urgency_level = float(state_manager.urgency_score)

        # 5. Customer tier one-hot (fallback to bronze)
        tier_vec = list(
            customer_tier_encoding.get(
                state_manager.customer_tier, customer_tier_encoding["bronze"]
            )
        )

        # 6. Tool result count, normalised against number of unique tools
        tool_result_count = min(
            len(state_manager.tool_results) / float(obs_tools_invoked_dim), 1.0
        )

        # 7. Resolution confidence — placeholder constant for now; will be
        # populated by the orchestration layer in later phases.
        resolution_confidence = 0.5

        # 8. Context features — 4 simple heuristic flags
        context_features = [
            1.0 if len(state_manager.tools_invoked) > 0 else 0.0,
            1.0 if state_manager.step_count > 5 else 0.0,
            1.0 if state_manager.urgency_score > 0.7 else 0.0,
            1.0 if state_manager.customer_tier == "gold" else 0.0,
        ]

        # 9. Oracle advice — one-hot over actions 0–11. Populated for the
        # single observation that follows a consult_llm step; cleared by
        # consume_oracle_advice() to enforce single-shot semantics. Policy
        # must still decide whether to follow the advice.
        oracle_advice_vec = [0.0] * obs_oracle_advice_dim
        advice = state_manager.consume_oracle_advice()
        if advice is not None and 0 <= advice < obs_oracle_advice_dim:
            oracle_advice_vec[advice] = 1.0

        # 10. Last tool failed — immediate signal for the policy
        last_tool_failed = [1.0 if state_manager.last_tool_failed else 0.0]

        return CustomerServiceObservation(
            query_embedding=query_embedding,
            tools_invoked=tools_invoked_vec,
            step_number=step_number,
            urgency_level=urgency_level,
            customer_tier_encoding=tier_vec,
            tool_result_count=tool_result_count,
            resolution_confidence=resolution_confidence,
            context_features=context_features,
            oracle_advice=oracle_advice_vec,
            last_tool_failed=last_tool_failed,
            done=False,
            reward=None,
            metadata={},
        )