"""
LangGraph Workflow — LLM-primary customer service resolution pipeline.

Four-node state graph:
  1. Triage       — classify the query and assess urgency (OpenAI LLM).
  2. LLM Rollout  — LLM engine decides every action; env executes.
  3. Synthesis    — OpenAI LLM composes the customer-facing answer from tool results.
  4. Escalation   — decide whether to escalate to a human agent.

The LLM is the PRIMARY action selector. No SAC agent or numeric embeddings.
"""

from typing import Any, Dict, List, Optional, TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, END

from src import logger
from src.core.constants import (
    env_max_steps,
    action_registry as _ACTION_REGISTRY,
)
from src.schemas.environment import CustomerServiceAction
from src.schemas.query import QueryData


# Maximum tool invocations per episode in the workflow (caps orphaned loops)
_MAX_TOOL_INVOCATIONS = 10

# Required tools per category — used when the workflow builds a QueryData.
_CATEGORY_REQUIRED_TOOLS: Dict[str, List[str]] = {
    "order_status": ["invoke_order_service", "invoke_logistics_service"],
    "refund":       ["invoke_order_service", "invoke_refund_service"],
    "account":      ["invoke_customer_service"],
    "auth":         ["invoke_customer_service", "invoke_auth_service"],
    "shipping":     ["invoke_logistics_service"],
    "inventory":    ["invoke_inventory_service"],
    "policy":       ["invoke_knowledge_base"],
    "complex":      ["invoke_customer_service", "invoke_order_service"],
}


# ── Workflow state schema ────────────────────────────────────────────────────


class WorkflowState(TypedDict):
    """Shared state flowing through the LangGraph nodes."""
    # Input
    query_text: str
    customer_tier: str

    # Set by triage
    category: str
    urgency: float
    should_auto_resolve: bool

    # Set by resolution loop
    steps: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    total_reward: float
    resolution_status: str
    resolution_text: str

    # Set by escalation check
    final_status: str
    escalation_reason: str

    # Internal references
    episode_id: str


# ── Node implementations ────────────────────────────────────────────────────


def _build_triage_node(llm_engine):
    """
    Triage node: classify the query category and assess urgency.
    Uses llm_engine.classify_category() (temperature=0 for determinism).
    """
    _MULTI_STEP_CATEGORIES = {"refund", "auth", "complex"}

    def triage(state: WorkflowState) -> WorkflowState:
        query_text = state["query_text"]
        customer_tier = state.get("customer_tier", "bronze")
        logger.info(f"workflow: triage for query '{query_text[:80]}'")

        category = llm_engine.classify_category(query_text, customer_tier)

        if customer_tier == "gold":
            urgency = 0.8
        elif category in ("refund", "auth", "complex"):
            urgency = 0.7
        else:
            urgency = 0.5

        should_auto_resolve = category not in _MULTI_STEP_CATEGORIES

        state["category"] = category
        state["urgency"] = urgency
        state["should_auto_resolve"] = should_auto_resolve

        logger.info(
            f"workflow: triage → category={category}, urgency={urgency}, "
            f"auto_resolve={should_auto_resolve}, tier={customer_tier}"
        )
        return state

    return triage


def _build_llm_rollout_node(llm_engine, env):
    """
    LLM rollout node: LLM decides every action; env executes.

    The LLM reads the structured text observation (CustomerServiceState) and
    calls decide() to pick the next action_id. No SAC agent or numeric
    observation vectors involved.

    Action 12 (consult_llm) is excluded — the LLM IS the agent, so asking
    it to consult itself would be circular.
    """
    def llm_rollout(state: WorkflowState) -> WorkflowState:
        logger.info(f"workflow: llm_rollout started (ep={state.get('episode_id', '?')})")

        steps_trace: List[Dict[str, Any]] = []
        collected_tool_results: List[Dict[str, Any]] = []
        total_reward = 0.0

        category = state.get("category") or "policy"
        required = list(_CATEGORY_REQUIRED_TOOLS.get(category, []))

        user_query = QueryData(
            query_text=state["query_text"],
            category=category,
            customer_tier=state.get("customer_tier") or "bronze",
            urgency_score=float(state.get("urgency") or 0.5),
            required_tools=required,
            expected_resolution="",
        )

        obs = env.reset(
            episode_id=state.get("episode_id") or str(uuid4()),
            query=user_query,
        )
        tool_count = 0

        logger.debug(
            f"workflow: llm_rollout env reset — category={category}, "
            f"required_tools={required}, tier={user_query.customer_tier}"
        )

        while not obs.done and tool_count < _MAX_TOOL_INVOCATIONS:
            # LLM picks the next action from the current structured state
            action_id = 7  # fallback: resolve_query
            try:
                decision = llm_engine.decide(env.state)
                action_id = int(decision.get("action_id", 7))
                # Prohibit consult_llm (action 12) — the LLM is already the agent
                if action_id == 12:
                    action_id = 7
            except Exception as exc:
                logger.warning(f"workflow: llm decide failed: {exc}; using resolve_query")

            action = CustomerServiceAction(action_id=action_id)
            obs = env.step(action)

            reward = obs.reward if obs.reward is not None else 0.0
            total_reward += reward

            # Collect tool results for synthesis
            tool_data: Optional[Dict[str, Any]] = None
            if obs.metadata.get("action_type") == "tool":
                env_tool_results = env.state.tool_results
                if env_tool_results:
                    latest = env_tool_results[-1]
                    tool_data = latest.get("result")
                    collected_tool_results.append(
                        {
                            "tool": latest.get("tool"),
                            "step": latest.get("step"),
                            "result": tool_data,
                        }
                    )
                tool_count += 1

            step_record = {
                "step": len(steps_trace) + 1,
                "action_id": action_id,
                "action_name": obs.metadata.get("action_name", "unknown"),
                "action_type": obs.metadata.get("action_type", "unknown"),
                "reward": reward,
                "done": obs.done,
                "tool_result": tool_data,
            }
            steps_trace.append(step_record)

            logger.debug(
                f"workflow: step {len(steps_trace)} action={action_id} "
                f"reward={reward:.2f} done={obs.done}"
            )

        final_state = env.state
        state["steps"] = steps_trace
        state["tool_results"] = collected_tool_results
        state["total_reward"] = total_reward
        state["resolution_status"] = final_state.resolution_status

        logger.info(
            f"workflow: llm_rollout complete status={final_state.resolution_status} "
            f"steps={len(steps_trace)} reward={total_reward:.2f}"
        )
        return state

    return llm_rollout


def _build_synthesis_node(llm_engine):
    """
    Synthesis node: LLM composes the customer-facing answer from tool results.

    When the agent requested customer information (action 8), the tool_results
    list is empty. Instead of calling the LLM, we emit a deterministic
    clarifying question based on the category.
    """
    _CLARIFICATION_MESSAGES: Dict[str, str] = {
        "order_status": (
            "To look up your order status, could you please provide your "
            "order ID? It usually looks like ORD-XXXXX."
        ),
        "refund": (
            "To process your refund request, could you please share the "
            "order ID for the item you'd like to return? It usually looks "
            "like ORD-XXXXX."
        ),
        "shipping": (
            "To track your shipment, could you please provide your tracking "
            "ID? It usually looks like TRK-XXXXXX."
        ),
        "inventory": (
            "To check availability, could you please share the product ID? "
            "It usually looks like PROD-XXXX."
        ),
    }

    def synthesis(state: WorkflowState) -> WorkflowState:
        steps = state.get("steps", [])
        last_action = steps[-1]["action_name"] if steps else ""

        if last_action == "request_customer_information":
            category = state.get("category", "")
            msg = _CLARIFICATION_MESSAGES.get(category)
            if msg:
                state["resolution_text"] = msg
                logger.info(
                    f"workflow: synthesis — clarification request "
                    f"(category={category}, no LLM call)"
                )
                return state
            state["resolution_text"] = (
                "To help you further, could you please provide a bit more "
                "information about your request?"
            )
            logger.info("workflow: synthesis — generic clarification request")
            return state

        state["resolution_text"] = llm_engine.synthesize_answer(
            query_text=state["query_text"],
            customer_tier=state.get("customer_tier", "bronze"),
            tool_results=state.get("tool_results", []),
            resolution_status=state.get("resolution_status", "in_progress"),
        )
        logger.info("workflow: synthesis complete")
        return state

    return synthesis


def _build_escalation_node():
    """Escalation check: determine final episode status."""
    def escalation_check(state: WorkflowState) -> WorkflowState:
        status = state.get("resolution_status", "in_progress")

        if status == "resolved":
            state["final_status"] = "resolved"
            state["escalation_reason"] = ""
        elif status == "escalated":
            state["final_status"] = "escalated"
            state["escalation_reason"] = "Agent determined human intervention needed"
        elif status == "routed":
            state["final_status"] = "routed"
            state["escalation_reason"] = "Routed to specialist department"
        else:
            state["final_status"] = "escalated"
            state["escalation_reason"] = "Auto-escalation: resolution loop did not terminate"

        logger.info(
            f"workflow: escalation check final_status={state['final_status']}"
        )
        return state

    return escalation_check


# ── Workflow builder ─────────────────────────────────────────────────────────


def create_workflow(env, llm_engine, **_kwargs) -> Any:
    """
    Build and compile the LLM-primary LangGraph workflow.

    Args:
        env:        CustomerServiceEnvironment.
        llm_engine: OpenAIDecisionEngine (triage + decide + synthesis).

    Extra keyword args (e.g. sac_agent) are silently ignored for backward
    compatibility with code that passes them.

    Returns:
        Compiled LangGraph workflow, callable via .invoke(state_dict).
    """
    graph = StateGraph(WorkflowState)

    graph.add_node("triage", _build_triage_node(llm_engine))
    graph.add_node("llm_rollout", _build_llm_rollout_node(llm_engine, env))
    graph.add_node("synthesis", _build_synthesis_node(llm_engine))
    graph.add_node("escalation_check", _build_escalation_node())

    # triage → llm_rollout → synthesis → escalation_check → END
    graph.set_entry_point("triage")
    graph.add_edge("triage", "llm_rollout")
    graph.add_edge("llm_rollout", "synthesis")
    graph.add_edge("synthesis", "escalation_check")
    graph.add_edge("escalation_check", END)

    workflow = graph.compile()
    logger.info(
        "LangGraph workflow compiled "
        "(triage → llm_rollout → synthesis → escalation) [LLM-primary]"
    )
    return workflow
