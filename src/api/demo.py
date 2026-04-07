"""
Demo API — endpoints for interactive query resolution via policy-primary pipeline.

The trained SAC agent picks every action; the OpenAI-compatible LLM handles
triage, in-env oracle (action 12), and response synthesis.

Routes (all under /rl-cas/demo):
  POST /query   — submit a customer query, get step-by-step resolution trace
  GET  /actions — list all available actions
"""

import os
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from src import logger
from src.core.constants import action_registry
from src.schemas.api_response import AppResponse

demo_router = APIRouter()

# ── Singleton pipeline (loaded once at startup) ─────────────────────────────

_CHECKPOINT_PATH = os.getenv("SAC_CHECKPOINT_PATH", "checkpoints/sac_final.pt")
_workflow = None


def _get_workflow():
    """Lazy-load the orchestration pipeline once."""
    global _workflow
    if _workflow is None:
        from src.service.orchestration import create_orchestration_pipeline

        if not os.path.exists(_CHECKPOINT_PATH):
            raise RuntimeError(
                f"SAC checkpoint not found at {_CHECKPOINT_PATH}. "
                f"Set SAC_CHECKPOINT_PATH env var or run training first."
            )
        _workflow = create_orchestration_pipeline(checkpoint_path=_CHECKPOINT_PATH)
        logger.info(f"demo pipeline loaded from {_CHECKPOINT_PATH}")
    return _workflow


# ── Request / response models ────────────────────────────────────────────────


class DemoQueryRequest(BaseModel):
    """Request body for submitting a demo query."""
    query_text: str = Field(..., min_length=1, description="Customer query text")
    customer_tier: Literal["bronze", "silver", "gold"] = Field(
        "bronze", description="Customer tier (bronze | silver | gold)"
    )


class DemoQueryResponse(BaseModel):
    """Response for a demo query resolution."""
    query_text: str
    customer_tier: str
    final_status: str
    resolution_text: str
    escalation_reason: str
    total_reward: float
    steps: list
    tool_results: list
    total_steps: int


# ── Endpoints ────────────────────────────────────────────────────────────────


@demo_router.post("/query", summary="Resolve a customer query via SAC policy + OpenAI synthesis")
async def resolve_query(request: DemoQueryRequest):
    """
    Submit a customer query and get a step-by-step resolution trace.

    The query flows through the policy-primary LangGraph workflow:
      1. Triage       — OpenAI LLM classifies the query
      2. SAC Rollout  — trained SAC policy picks every action
      3. Synthesis    — OpenAI LLM composes the customer-facing answer
      4. Escalation   — determine final status
    """
    try:
        workflow = _get_workflow()

        initial_state = {
            "query_text": request.query_text,
            "customer_tier": request.customer_tier,
            "category": "",
            "urgency": 0.0,
            "should_auto_resolve": True,
            "steps": [],
            "tool_results": [],
            "total_reward": 0.0,
            "resolution_status": "in_progress",
            "resolution_text": "",
            "final_status": "",
            "escalation_reason": "",
            "episode_id": "",
        }

        result = workflow.invoke(initial_state)

        response = DemoQueryResponse(
            query_text=request.query_text,
            customer_tier=request.customer_tier,
            final_status=result.get("final_status", "unknown"),
            resolution_text=result.get("resolution_text", ""),
            escalation_reason=result.get("escalation_reason", ""),
            total_reward=result.get("total_reward", 0.0),
            steps=result.get("steps", []),
            tool_results=result.get("tool_results", []),
            total_steps=len(result.get("steps", [])),
        )

        logger.info(
            f"demo query resolved: status={response.final_status}, "
            f"steps={response.total_steps}, reward={response.total_reward:.2f}"
        )
        return AppResponse(response=response.model_dump()).model_dump(mode="json")

    except Exception as exc:
        logger.error(f"demo query failed: {exc}")
        return AppResponse(
            response={"error": str(exc), "message": "Query resolution failed"}
        ).model_dump(mode="json")


@demo_router.get("/actions", summary="List all available actions")
async def list_actions():
    """List all available actions in the RL environment."""
    actions = []
    for aid, (atype, aname) in sorted(action_registry.items()):
        actions.append({
            "action_id": aid,
            "action_type": atype,
            "action_name": aname,
        })
    return AppResponse(response={"actions": actions, "total": len(actions)}).model_dump(mode="json")
