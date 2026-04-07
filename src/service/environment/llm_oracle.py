"""
LLMOracle — in-environment advice provider for the consult_llm meta-action.
When the policy picks action 12 (consult_llm), the environment calls
`LLMOracle.suggest(state)` to obtain a recommended next action. The result
is stored on StateManager.pending_oracle_advice and surfaced as a one-hot
feature in the NEXT observation, so the policy decides whether to follow.

The oracle reuses `OpenAIDecisionEngine` verbatim — we do not re-prompt or
retrain. The only behaviour we enforce on top is:

  * Recursive consults are forbidden. If the LLM ever returns action_id >= 12
    (the consult_llm action itself), we collapse it to action 7 (resolve_query)
    so the advice is always a concrete next move.

Two oracle implementations ship here:

  * OpenAILLMOracle — real OpenAI call via the existing decision engine.
    Used at inference time and in a small fraction of training episodes.

  * StubOracle — cheap, deterministic substitute used during most training
    episodes to keep wall-clock costs down. It returns a valid non-meta
    action chosen with a simple heuristic over the query category.

Both expose the same `suggest(state) -> dict` contract.
"""

import random
from typing import Dict

from src import logger
from src.schemas.environment import CustomerServiceState


class LLMOracle:
    """Abstract contract: suggest a non-meta action id for the given state."""

    def suggest(self, state: CustomerServiceState) -> Dict:
        raise NotImplementedError


class OpenAILLMOracle(LLMOracle):
    """Real OpenAI-backed oracle reusing OpenAIDecisionEngine."""

    # The max non-meta action id the oracle is permitted to return. Recursive
    # consult (action 12) collapses to resolve_query (7).
    _MAX_NON_META_ACTION = 11
    _FALLBACK_ACTION = 7  # resolve_query

    def __init__(self, llm_engine):
        self._engine = llm_engine

    def suggest(self, state: CustomerServiceState) -> Dict:
        try:
            decision = self._engine.decide(state)
        except Exception as exc:
            logger.error(f"llm_oracle: openai call failed ({exc}); falling back")
            return {
                "action_id": self._FALLBACK_ACTION,
                "reasoning": f"oracle fallback after error: {exc}",
            }

        action_id = int(decision.get("action_id", self._FALLBACK_ACTION))
        reasoning = str(decision.get("reasoning", ""))

        # Prevent recursive consult + out-of-range values.
        if action_id < 0 or action_id > self._MAX_NON_META_ACTION:
            logger.warning(
                f"llm_oracle: collapsing invalid/recursive action_id={action_id} "
                f"to {self._FALLBACK_ACTION}"
            )
            action_id = self._FALLBACK_ACTION

        return {"action_id": action_id, "reasoning": reasoning}


# Backward-compatible alias — any code still importing GeminiLLMOracle will
# transparently use the OpenAI-backed implementation.
GeminiLLMOracle = OpenAILLMOracle


class StubOracle(LLMOracle):
    """
    Deterministic training-time oracle — no LLM calls.

    Maps the query category to a sensible first tool. Used during the bulk of
    training episodes so wall-clock stays feasible; a small fraction of
    episodes still use OpenAILLMOracle so the policy also sees realistic
    oracle noise.
    """

    _CATEGORY_TO_ACTION: Dict[str, int] = {
        "order_status": 0,   # invoke_order_service
        "refund":       1,   # invoke_refund_service
        "account":      2,   # invoke_customer_service
        "auth":         3,   # invoke_auth_service
        "shipping":     4,   # invoke_logistics_service
        "inventory":    5,   # invoke_inventory_service
        "policy":       6,   # invoke_knowledge_base
        "complex":      2,   # start with customer context
    }

    def __init__(self, rng_seed: int = 0):
        self._rng = random.Random(rng_seed)

    def suggest(self, state: CustomerServiceState) -> Dict:
        action_id = self._CATEGORY_TO_ACTION.get(state.query_category, 6)
        # If the suggested tool is already invoked, advise resolve_query so
        # the policy gets a gentle push toward termination.
        if action_registry_name(action_id) in state.tools_invoked_names:
            action_id = 7
        return {
            "action_id": action_id,
            "reasoning": f"stub oracle: category={state.query_category} -> action={action_id}",
        }



def action_registry_name(action_id: int) -> str:
    """Local helper to avoid a circular import of src.core.constants at type-check time."""
    from src.core.constants import action_registry
    entry = action_registry.get(action_id)
    return entry[1] if entry else ""


class ProbabilisticOracle(LLMOracle):
    """
    Training-time oracle that delegates to OpenAILLMOracle for a fraction of
    calls and to StubOracle otherwise. Lets the policy see some realistic
    LLM noise without paying for API calls on every episode.
    """

    def __init__(self, llm_oracle: OpenAILLMOracle, stub_oracle: StubOracle, llm_prob: float = 0.1):
        self._llm = llm_oracle
        self._stub = stub_oracle
        self._llm_prob = max(0.0, min(1.0, llm_prob))
        self._rng = random.Random(42)

    def suggest(self, state: CustomerServiceState) -> Dict:
        if self._rng.random() < self._llm_prob:
            return self._llm.suggest(state)
        return self._stub.suggest(state)
