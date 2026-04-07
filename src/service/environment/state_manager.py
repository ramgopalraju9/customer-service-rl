"""
StateManager — internal mutable per-episode state.

This is NOT the openenv.core.State object. It is an internal helper that
tracks episode progress, accumulates tool invocations, and is converted to
a CustomerServiceState when the environment's `state` property is read.
"""

import re
from typing import Dict, List, Optional
from uuid import uuid4

from src.schemas.environment import CustomerServiceState
from src.schemas.query import QueryData

# ── ID extraction ───────────────────────────────────────────────────────────
#
# At episode init we scrape structured IDs out of the customer's free-text
# query once, so tools can pull them from the shared episode context without
# re-parsing on every step. When a pattern is absent we fall back to a
# deterministic placeholder — the mock backend (MockDataFactory) hashes any
# well-formed ID to a consistent response, so placeholders are always valid.

_ORDER_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
_TRACKING_RE = re.compile(r"\bTRK-\d+\b", re.IGNORECASE)
_CUSTOMER_RE = re.compile(r"\bCUST-\d+\b", re.IGNORECASE)
_PRODUCT_RE = re.compile(r"\bPROD-\d+\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")

_ID_FALLBACKS: Dict[str, str] = {
    "order_id": "ORD-00000",
    "tracking_id": "TRK-000000",
    "customer_id": "CUST-0000",
    "product_id": "PROD-0000",
    "email": "user@example.com",
}


def extract_ids(text: str) -> Dict[str, str]:
    """Extract structured IDs from a free-text query, filling gaps with fallbacks."""
    ids = dict(_ID_FALLBACKS)
    if m := _ORDER_RE.search(text):
        ids["order_id"] = m.group(0).upper()
    if m := _TRACKING_RE.search(text):
        ids["tracking_id"] = m.group(0).upper()
    if m := _CUSTOMER_RE.search(text):
        ids["customer_id"] = m.group(0).upper()
    if m := _PRODUCT_RE.search(text):
        ids["product_id"] = m.group(0).upper()
    if m := _EMAIL_RE.search(text):
        ids["email"] = m.group(0)
    return ids


def ids_present(text: str) -> Dict[str, bool]:
    """Check which IDs were explicitly present in the query text (not fallbacks)."""
    return {
        "order_id": bool(_ORDER_RE.search(text)),
        "tracking_id": bool(_TRACKING_RE.search(text)),
        "customer_id": bool(_CUSTOMER_RE.search(text)),
        "product_id": bool(_PRODUCT_RE.search(text)),
        "email": bool(_EMAIL_RE.search(text)),
    }


class StateManager:
    """Mutable tracker for a single RL episode."""

    def __init__(
        self,
        query_data: QueryData,
        max_steps: int,
        episode_id: Optional[str] = None,
    ):
        self.episode_id: str = episode_id or str(uuid4())
        self.query_text: str = query_data.query_text
        self.query_category: str = query_data.category
        self.customer_tier: str = query_data.customer_tier
        self.urgency_score: float = query_data.urgency_score
        self.required_tools: List[str] = list(query_data.required_tools)
        self.max_steps: int = max_steps

        # Parse once; tools will read this from get_context()
        self.extracted_ids: Dict[str, str] = extract_ids(query_data.query_text)
        self.ids_present: Dict[str, bool] = ids_present(query_data.query_text)

        self.step_count: int = 0
        self.tools_invoked: List[str] = []
        self.tool_results: List[Dict] = []
        self.resolution_status: str = "in_progress"
        self.terminal_action: Optional[str] = None
        self.cumulative_reward: float = 0.0

        # Last action error — populated when a tool returns success=false.
        # Cleared at the start of each new step.
        self.last_action_error: Optional[str] = None

        # Oracle delegation state. When the policy picks action 12 (consult_llm),
        # the env stores the LLM-suggested action id here so the observation
        # builder can surface it as a one-hot feature on the NEXT step. The
        # consumer (ObservationBuilder) should call consume_oracle_advice() to
        # read-and-clear the value atomically.
        self.pending_oracle_advice: Optional[int] = None
        self.last_oracle_reasoning: str = ""
        self.oracle_consult_count: int = 0

        # Tool failure tracking — set after each tool call so the observation
        # builder and reward calculator can react immediately.
        self.last_tool_failed: bool = False

    # ── Mutation ─────────────────────────────────────────────────────────

    def record_tool_invocation(self, tool_name: str, result: Dict) -> None:
        """Append a tool call and its result to episode history.

        Also harvests any structured IDs (order_id, tracking_id, customer_id,
        etc.) found in the tool's response data and promotes them into
        extracted_ids / ids_present so subsequent tools can use them. This is
        the key mechanism that lets invoke_logistics_service succeed after
        invoke_order_service returns a tracking_id.
        """
        self.tools_invoked.append(tool_name)
        self.tool_results.append(
            {"tool": tool_name, "result": result, "step": self.step_count}
        )
        # Track whether this tool call failed (for observation + reward)
        self.last_tool_failed = not result.get("success", False)
        # Capture error message for the observation
        if self.last_tool_failed:
            self.last_action_error = result.get("error") or result.get("message") or "tool call failed"
        else:
            self.last_action_error = None
        # Harvest IDs from successful tool responses
        if result.get("success") and isinstance(result.get("data"), dict):
            self._harvest_ids_from_result(result["data"])

    def _harvest_ids_from_result(self, data: Dict) -> None:
        """Scan a tool result dict for structured IDs and update state."""
        _KEY_TO_FIELD = {
            "order_id": ("order_id", _ORDER_RE),
            "tracking_id": ("tracking_id", _TRACKING_RE),
            "customer_id": ("customer_id", _CUSTOMER_RE),
            "product_id": ("product_id", _PRODUCT_RE),
            "email": ("email", _EMAIL_RE),
        }
        for key, (field, regex) in _KEY_TO_FIELD.items():
            val = data.get(key)
            if val and isinstance(val, str) and regex.search(val):
                if not self.ids_present.get(field):
                    self.extracted_ids[field] = val
                    self.ids_present[field] = True

    def record_terminal_action(self, action_name: str) -> None:
        """Record the terminal action and derive resolution status."""
        self.terminal_action = action_name
        if action_name == "resolve_query":
            self.resolution_status = "resolved"
        elif action_name == "escalate_to_human_agent":
            self.resolution_status = "escalated"
        else:
            self.resolution_status = "routed"

    def increment_step(self) -> None:
        self.step_count += 1

    def add_reward(self, reward: float) -> None:
        self.cumulative_reward += reward

    def record_oracle_consult(self, suggested_action_id: int, reasoning: str) -> None:
        """Record an LLM-oracle suggestion for the NEXT observation to surface."""
        self.pending_oracle_advice = suggested_action_id
        self.last_oracle_reasoning = reasoning
        self.oracle_consult_count += 1

    def consume_oracle_advice(self) -> Optional[int]:
        """Return the pending oracle advice and clear it (single-shot read)."""
        advice = self.pending_oracle_advice
        self.pending_oracle_advice = None
        return advice

    # ── Read-only views ──────────────────────────────────────────────────

    def get_context(self) -> Dict:
        """Context dict passed to tool executor on every invocation."""
        return {
            "query_text": self.query_text,
            "query_category": self.query_category,
            "customer_tier": self.customer_tier,
            "tools_invoked": list(self.tools_invoked),
            "tool_results": list(self.tool_results),
            "step": self.step_count,
            "extracted_ids": dict(self.extracted_ids),
            "ids_present": dict(self.ids_present),
        }

    def to_state(self) -> CustomerServiceState:
        """Convert to the openenv.core.State subclass."""
        return CustomerServiceState(
            episode_id=self.episode_id,
            step_count=self.step_count,
            query_text=self.query_text,
            query_category=self.query_category,
            customer_tier=self.customer_tier,
            urgency_score=self.urgency_score,
            tools_invoked_names=list(self.tools_invoked),
            tool_results=list(self.tool_results),
            resolution_status=self.resolution_status,
            escalation_reason=self.terminal_action or "",
            required_tools=list(self.required_tools),
            last_action_error=self.last_action_error,
            pending_oracle_advice=self.pending_oracle_advice,
            oracle_consult_count=self.oracle_consult_count,
        )
