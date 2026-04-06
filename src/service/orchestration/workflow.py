"""
LangGraph Workflow — policy-primary customer service resolution pipeline.

Four-node state graph:
  1. Triage       — classify the query and assess urgency (Gemini).
  2. SAC Rollout  — trained SAC policy picks every action; env executes.
  3. Synthesis    — Gemini composes the customer-facing answer from tool results.
  4. Escalation   — decide whether to escalate to a human agent.

The SAC agent is the primary decider. Gemini has two narrow roles:
  - In-env oracle: called only when the policy selects action 12 (consult_llm).
  - Response synthesis: composes prose from structured tool results.
"""

from typing import Any, Dict, List, Optional, TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, END

from src import logger
from src.core.constants import (
    env_max_steps,
    orch_max_tool_invocations,
)
from src.schemas.environment import CustomerServiceAction
from src.schemas.query import QueryData


# Minimum required tools per intent — mirrors query_generator._INTENT_SPEC,
# but lives here because the demo path builds QueryData from the user query
# rather than sampling from the training corpus.
_CATEGORY_REQUIRED_TOOLS: Dict[str, List[str]] = {
    "order_status": ["invoke_order_service"],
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


def _build_triage_node(gemini_engine):
    """
    Triage node: classify the query category and urgency.

    Uses Gemini to analyse the query and determine:
      - What category it falls into
      - How urgent it is
      - Whether it can be auto-resolved or needs routing
    """
    def triage(state: WorkflowState) -> WorkflowState:
        logger.info(f"workflow: triage for query '{state['query_text'][:80]}...'")

        # Use Gemini for classification via a lightweight prompt
        from src.schemas.environment import CustomerServiceState

        # Build a minimal state for the engine. query_category must be one
        # of constants.query_intent_types; "policy" is the neutral default
        # since it maps to the knowledge_base tool and has no hard prereqs.
        mock_state = CustomerServiceState(
            query_text=state["query_text"],
            query_category="policy",
            customer_tier=state.get("customer_tier", "bronze"),
            urgency_score=0.5,
            step_count=0,
            resolution_status="in_progress",
        )

        decision = gemini_engine.decide(mock_state)

        # Infer category from the first action the LLM would take. Only
        # actions 0-6 carry intent information; terminal actions (7-11) are
        # routing decisions and should fall back to "complex".
        action_id = decision["action_id"]
        category_map = {
            0: "order_status",
            1: "refund",
            2: "account",
            3: "auth",
            4: "shipping",
            5: "inventory",
            6: "policy",
        }
        inferred_category = category_map.get(action_id, "complex")

        state["category"] = inferred_category
        state["urgency"] = 0.7 if state.get("customer_tier") == "gold" else 0.5
        state["should_auto_resolve"] = action_id < 7  # Tool action → auto resolve

        logger.info(
            f"workflow: triage result category={inferred_category}, "
            f"urgency={state['urgency']}, auto_resolve={state['should_auto_resolve']}"
        )
        return state

    return triage


def _build_sac_rollout_node(sac_agent, env):
    """
    SAC rollout node: trained policy picks every action, env executes.

    The SAC agent is the primary decider. When it picks action 12
    (consult_llm), the environment internally calls the LLM oracle and
    surfaces the advice in the next observation — the policy then decides
    whether to follow that advice.

    Produces a step trace with Q-values for every action considered,
    oracle consultation markers, and collected tool results for synthesis.
    """
    def sac_rollout(state: WorkflowState) -> WorkflowState:
        logger.info(f"workflow: sac_rollout started (ep={state.get('episode_id', '?')})")

        steps_trace: List[Dict[str, Any]] = []
        collected_tool_results: List[Dict[str, Any]] = []
        total_reward = 0.0

        category = state.get("category") or "policy"
        user_query = QueryData(
            query_text=state["query_text"],
            category=category,
            customer_tier=state.get("customer_tier") or "bronze",
            urgency_score=float(state.get("urgency") or 0.5),
            required_tools=list(_CATEGORY_REQUIRED_TOOLS.get(category, [])),
            expected_resolution="",
        )

        obs = env.reset(
            episode_id=state.get("episode_id") or str(uuid4()),
            query=user_query,
        )
        obs_vec = obs.to_numpy()
        tool_count = 0

        while not obs.done and tool_count < orch_max_tool_invocations:
            # SAC selects action with Q-value introspection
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


def _build_synthesis_node(gemini_engine):
    """
    Synthesis node: Gemini composes the customer-facing answer from tool results.

    This is the ONLY place Gemini drives output at inference — the action
    selection is entirely SAC's responsibility.
    """
    def synthesis(state: WorkflowState) -> WorkflowState:
        state["resolution_text"] = gemini_engine.synthesize_answer(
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


def create_workflow(sac_agent, env, gemini_engine) -> Any:
    """
    Build and compile the policy-primary LangGraph workflow.

    Args:
        sac_agent:     Trained SACAgent (primary action selector).
        env:           CustomerServiceEnvironment (with LLM oracle injected).
        gemini_engine: GeminiDecisionEngine (triage + synthesis only).

    Returns:
        Compiled LangGraph workflow, callable via .invoke(state_dict).
    """
    graph = StateGraph(WorkflowState)

    graph.add_node("triage", _build_triage_node(gemini_engine))
    graph.add_node("sac_rollout", _build_sac_rollout_node(sac_agent, env))
    graph.add_node("synthesis", _build_synthesis_node(gemini_engine))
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
        "(triage → sac_rollout → synthesis → escalation)"
    )
    return workflow
