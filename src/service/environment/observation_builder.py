"""
ObservationBuilder — constructs CustomerServiceObservation instances from
the internal StateManager snapshot.
"""

from src.core.constants import (
    customer_tier_encoding,
    obs_oracle_advice_dim,
    obs_tools_invoked_dim,
    obs_tool_result_status_dim,
    obs_category_encoding_dim,
    tool_name_to_index,
    query_intent_types,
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

        # 1. Query embedding (256-dim OpenAI text-embedding-3-small)
        query_embedding = self.episode_manager.encode_query(
            state_manager.query_text
        ).tolist()

        # 2. Tools invoked binary vector (7-dim)
        tools_invoked_vec = [0.0] * obs_tools_invoked_dim
        for tool_name in state_manager.tools_invoked:
            idx = tool_name_to_index.get(tool_name)
            if idx is not None:
                tools_invoked_vec[idx] = 1.0

        # 3. Tool result status vector (7-dim): -1.0=failed, 0.0=not-called, 1.0=success
        # Build a per-tool last-result map (last call for a given tool wins if called multiple times)
        _tool_status_map: dict = {}
        for entry in state_manager.tool_results:
            tool_name = entry.get("tool", "")
            success = entry.get("result", {}).get("success", False)
            _tool_status_map[tool_name] = 1.0 if success else -1.0

        tool_result_status_vec = [0.0] * obs_tool_result_status_dim
        for tool_name, idx in tool_name_to_index.items():
            if tool_name in _tool_status_map:
                tool_result_status_vec[idx] = _tool_status_map[tool_name]

        # 4. Normalised step number
        step_number = (
            min(state_manager.step_count / state_manager.max_steps, 1.0)
            if state_manager.max_steps > 0
            else 0.0
        )

        # 5. Urgency (already normalised on QueryData)
        urgency_level = float(state_manager.urgency_score)

        # 6. Customer tier one-hot (fallback to bronze)
        tier_vec = list(
            customer_tier_encoding.get(
                state_manager.customer_tier, customer_tier_encoding["bronze"]
            )
        )

        # 7. Tool result count, normalised against number of unique tools
        tool_result_count = min(
            len(state_manager.tool_results) / float(obs_tools_invoked_dim), 1.0
        )

        # 8. Resolution confidence — ratio of required tools already called.
        # Falls back to 0.0 when no required tools specified (e.g. category=complex).
        # Capped at 1.0.
        required = state_manager.required_tools
        if required:
            called_required = sum(
                1 for t in required if t in state_manager.tools_invoked
            )
            resolution_confidence = min(called_required / len(required), 1.0)
        else:
            resolution_confidence = 0.0

        # 9. Context features — 4 heuristic flags
        context_features = [
            1.0 if len(state_manager.tools_invoked) > 0 else 0.0,
            1.0 if state_manager.step_count > 5 else 0.0,
            1.0 if state_manager.urgency_score > 0.7 else 0.0,
            1.0 if state_manager.customer_tier == "gold" else 0.0,
        ]

        # 10. Category encoding — 8-dim one-hot over query intent types.
        # Order matches query_intent_types in constants:
        #   [order_status, refund, account, auth, shipping, inventory, policy, complex]
        category_encoding_vec = [0.0] * obs_category_encoding_dim
        cat = state_manager.query_category
        if cat in query_intent_types:
            category_encoding_vec[query_intent_types.index(cat)] = 1.0

        # 11. Oracle advice — one-hot over actions 0–11. Populated for the
        # single observation that follows a consult_llm step; cleared by
        # consume_oracle_advice() to enforce single-shot semantics. Policy
        # still decides whether to follow the advice.
        oracle_advice_vec = [0.0] * obs_oracle_advice_dim
        advice = state_manager.consume_oracle_advice()
        if advice is not None and 0 <= advice < obs_oracle_advice_dim:
            oracle_advice_vec[advice] = 1.0

        # 12. Last tool failed — immediate decision signal for the policy
        last_tool_failed = [1.0 if state_manager.last_tool_failed else 0.0]

        # 13. IDs present — 5-dim binary vector telling the agent which
        # structured IDs were found in the customer query (or harvested from
        # earlier tool results). Order: order_id, tracking_id, customer_id,
        # product_id, email — matches obs_ids_present_dim in constants.
        _ids = state_manager.ids_present
        ids_present_vec = [
            1.0 if _ids.get("order_id") else 0.0,
            1.0 if _ids.get("tracking_id") else 0.0,
            1.0 if _ids.get("customer_id") else 0.0,
            1.0 if _ids.get("product_id") else 0.0,
            1.0 if _ids.get("email") else 0.0,
        ]

        return CustomerServiceObservation(
            query_embedding=query_embedding,
            tools_invoked=tools_invoked_vec,
            tool_result_status=tool_result_status_vec,
            step_number=step_number,
            urgency_level=urgency_level,
            customer_tier_encoding=tier_vec,
            tool_result_count=tool_result_count,
            resolution_confidence=resolution_confidence,
            context_features=context_features,
            category_encoding=category_encoding_vec,
            oracle_advice=oracle_advice_vec,
            last_tool_failed=last_tool_failed,
            ids_present=ids_present_vec,
            done=False,
            reward=None,
            metadata={},
        )