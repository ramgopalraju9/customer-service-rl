"""
LangGraph Workflow — policy-primary customer service resolution pipeline.

Four-node state graph:
  1. Triage       — classify the query and assess urgency (OpenAI LLM).
  2. SAC Rollout  — trained SAC policy picks every action; env executes.
  3. Synthesis    — OpenAI LLM composes the customer-facing answer from tool results.
  4. Escalation   — decide whether to escalate to a human agent.

The SAC agent is the primary decider. The OpenAI LLM has two narrow roles:
  - In-env oracle: called only when the policy selects action 12 (consult_llm).
  - Response synthesis: composes prose from structured tool results.

NO GUARDRAILS: The trained SAC policy has ids_present (5-dim) in its
observation vector so it can decide whether to request information or call
tools directly.  All action selection is done by the agent.
"""

from typing import Any, Dict, List, Optional, TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, END

from src import logger
from src.core.constants import (
    orch_max_tool_invocations,
    action_registry as _ACTION_REGISTRY,
)
from src.schemas.environment import CustomerServiceAction
from src.schemas.query import QueryData


# Minimum required tools per intent — mirrors query_generator._INTENT_SPEC,
# but lives here because the demo path builds QueryData from the user query
# rather than sampling from the training corpus.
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

    # Internal references (not serialised to API)
    episode_id: str


# ── Node implementations ────────────────────────────────────────────────────


def _build_triage_node(llm_engine):
    """
    Triage node: classify the query category and assess urgency.

    Uses llm_engine.classify_category() — a dedicated zero-temperature
    classification call — to determine the query intent.  This is the ONLY
    OpenAI call in the triage node; it returns a plain category string, never
    an action_id.  The SAC policy is the action selector; triage only sets up
    the correct environment signals (category_encoding, required_tools,
    resolution_confidence) so the SAC observation is in-distribution.
    """
    # Categories where the agent must call multiple tools before resolving.
    _MULTI_STEP_CATEGORIES = {"refund", "auth", "complex"}

    def triage(state: WorkflowState) -> WorkflowState:
        query_text = state["query_text"]
        customer_tier = state.get("customer_tier", "bronze")
        logger.info(f"workflow: triage for query '{query_text[:80]}'")

        # Ask OpenAI to classify — temperature=0.0, returns one of 8 strings.
        category = llm_engine.classify_category(query_text, customer_tier)

        # Urgency: gold tier is always high; refund/auth/complex are elevated.
        if customer_tier == "gold":
            urgency = 0.8
        elif category in ("refund", "auth", "complex"):
            urgency = 0.7
        else:
            urgency = 0.5

        # should_auto_resolve: True for single-tool categories.
        # Multi-step queries (refund, auth, complex) need several tools.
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


def _build_sac_rollout_node(sac_agent, env):
    """
    SAC rollout node: trained policy picks every action, env executes.

    The SAC agent is the SOLE decider at every step — NO guardrails.
    The 307-dim observation includes ids_present (5 binary flags) so the
    agent can see whether order_id, tracking_id, customer_id, product_id,
    and email are present in the query, enabling it to learn when to
    request information vs. call tools directly.

    OpenAI is only consulted when SAC itself selects action 12 (consult_llm),
    and the oracle response appears as a one-hot hint in the NEXT observation.
    """
    def sac_rollout(state: WorkflowState) -> WorkflowState:
        logger.info(f"workflow: sac_rollout started (ep={state.get('episode_id', '?')})")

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
        obs_vec = obs.to_numpy()
        tool_count = 0

        logger.debug(
            f"workflow: sac_rollout env reset — category={category}, "
            f"required_tools={required}, tier={user_query.customer_tier}, "
            f"urgency={user_query.urgency_score}"
        )

        while not obs.done and tool_count < orch_max_tool_invocations:
            # SAC selects action with Q-value introspection — NO overrides
            action_id, q_values = sac_agent.select_action_with_q(
                obs_vec, deterministic=True,
            )

            action = CustomerServiceAction(action_id=action_id)
            obs = env.step(action)
            obs_vec = obs.to_numpy()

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
                "q_values": q_values.tolist(),
                "oracle_consulted": obs.metadata.get("oracle_consulted", False),
                "oracle_advice": obs.metadata.get("oracle_advice"),
                "done": obs.done,
                "tool_result": tool_data,
            }
            steps_trace.append(step_record)

            logger.debug(
                f"workflow: step {len(steps_trace)} action={action_id} "
                f"reward={reward:.2f} oracle={step_record['oracle_consulted']} "
                f"done={obs.done}"
            )

        final_state = env.state
        state["steps"] = steps_trace
        state["tool_results"] = collected_tool_results
        state["total_reward"] = total_reward
        state["resolution_status"] = final_state.resolution_status

        logger.info(
            f"workflow: sac_rollout complete status={final_state.resolution_status} "
            f"steps={len(steps_trace)} reward={total_reward:.2f} "
            f"oracle_consults={final_state.oracle_consult_count}"
        )
        return state

    return sac_rollout


def _build_synthesis_node(llm_engine):
    """
    Synthesis node: LLM composes the customer-facing answer from tool results.

    Special case — request_customer_information (action 8):
      When SAC terminates with this action the tool_results list is empty and
      resolution_status="routed". Without special handling the LLM would
      generate a generic "routed" message. Instead we emit a precise
      clarifying question that tells the customer exactly what ID is needed.
      This path skips the LLM entirely (deterministic, fast, zero cost).

    All other outcomes use the full LLM synthesis path.
    """
    # Category → natural-language clarifying question for missing required ID.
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

        # ── request_customer_information shortcut ────────────────────────────
        # SAC decided more info is needed before proceeding. Generate a
        # precise clarifying question; skip the (costly) LLM synthesis call.
        if last_action == "request_customer_information":
            category = state.get("category", "")
            msg = _CLARIFICATION_MESSAGES.get(category)
            if msg:
                state["resolution_text"] = msg
                logger.info(
                    f"workflow: synthesis — clarification request "
                    f"(category={category}, no LLM call needed)"
                )
                return state
            # Fallback for categories without a specific message (account/auth/complex)
            state["resolution_text"] = (
                "To help you further, could you please provide a bit more "
                "information about your request?"
            )
            logger.info("workflow: synthesis — generic clarification request")
            return state

        # ── Full LLM synthesis for all other outcomes ────────────────────────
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
    """
    Escalation check node: decide if the resolution was adequate.

    Reviews the resolution outcome and determines the final status:
      - If resolved successfully → confirmed
      - If escalated → pass through
      - If routed → pass through
      - If failed/truncated → escalate
    """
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
            # Fallback — if still in_progress after resolution loop, escalate
            state["final_status"] = "escalated"
            state["escalation_reason"] = "Auto-escalation: resolution loop did not terminate"

        logger.info(
            f"workflow: escalation check final_status={state['final_status']}"
        )
        return state

    return escalation_check


# ── Workflow builder ─────────────────────────────────────────────────────────


def create_workflow(sac_agent, env, llm_engine) -> Any:
    """
    Build and compile the policy-primary LangGraph workflow.

    Args:
        sac_agent:  Trained SACAgent (primary action selector).
        env:        CustomerServiceEnvironment (with LLM oracle injected).
        llm_engine: OpenAIDecisionEngine (triage + synthesis only).

    Returns:
        Compiled LangGraph workflow, callable via .invoke(state_dict).
    """
    graph = StateGraph(WorkflowState)

    graph.add_node("triage", _build_triage_node(llm_engine))
    graph.add_node("sac_rollout", _build_sac_rollout_node(sac_agent, env))
    graph.add_node("synthesis", _build_synthesis_node(llm_engine))
    graph.add_node("escalation_check", _build_escalation_node())

    # triage → sac_rollout → synthesis → escalation_check → END
    graph.set_entry_point("triage")
    graph.add_edge("triage", "sac_rollout")
    graph.add_edge("sac_rollout", "synthesis")
    graph.add_edge("synthesis", "escalation_check")
    graph.add_edge("escalation_check", END)

    workflow = graph.compile()
    logger.info(
        "LangGraph workflow compiled "
        "(triage → sac_rollout → synthesis → escalation) [OpenAI engine]"
    )
    return workflow
