"""
Evaluation API — endpoints for running SAC evaluation.

Routes (all under /rl-cas/evaluation):
  POST /run     — run evaluation episodes
  GET  /results — latest evaluation results
"""

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from src import logger
from src.schemas.api_response import AppResponse

evaluation_router = APIRouter()

# ── Module-level state ────────────────────────────────────────────────────────

_latest_results = None


class EvaluationRunRequest(BaseModel):
    """Request body for running evaluation."""
    num_episodes: Optional[int] = Field(10, description="Number of evaluation episodes")
    deterministic: Optional[bool] = Field(True, description="Use deterministic policy")
    checkpoint_path: Optional[str] = Field(None, description="Path to agent checkpoint")


@evaluation_router.post("/run", summary="Run evaluation episodes")
async def run_evaluation(request: EvaluationRunRequest):
    """Run evaluation episodes with the trained agent."""
    global _latest_results

    try:
        from src.service.training import create_trainer

        trainer = create_trainer()

        # Load checkpoint if specified
        if request.checkpoint_path:
            trainer.agent.load(request.checkpoint_path)
            logger.info(f"evaluation: loaded checkpoint {request.checkpoint_path}")

        results = trainer.evaluate(
            num_episodes=request.num_episodes,
            deterministic=request.deterministic,
        )
        _latest_results = results

        logger.info(
            f"evaluation complete: {results['num_episodes']} episodes, "
            f"avg_reward={results['avg_reward']:.2f}, "
            f"resolution_rate={results['resolution_rate']:.2%}"
        )
        return AppResponse(response=results).model_dump(mode="json")

    except Exception as exc:
        logger.error(f"evaluation failed: {exc}")
        return AppResponse(
            response={"error": str(exc), "message": "Evaluation failed"}
        ).model_dump(mode="json")


@evaluation_router.get("/results", summary="Get latest evaluation results")
async def get_evaluation_results():
    """Get the latest evaluation results."""
    if _latest_results is None:
        return AppResponse(
            response={"message": "No evaluation has been run yet"}
        ).model_dump(mode="json")
    return AppResponse(response=_latest_results).model_dump(mode="json")
