"""
Training API — endpoints for managing SAC training runs.

Routes (all under /rl-cas/training):
  POST /start    — kick off a training run (background task)
  GET  /status   — current training progress
  POST /stop     — request graceful stop
  GET  /metrics  — latest training metrics
"""

from typing import Optional

from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel, Field

from src import logger
from src.schemas.api_response import AppResponse

training_router = APIRouter()

# ── Module-level state (single training run at a time) ────────────────────────

_trainer = None
_training_task = None
_training_status = {
    "state": "idle",       # idle | running | stopping | completed | failed
    "episode": 0,
    "total_episodes": 0,
    "message": "",
}


class TrainingStartRequest(BaseModel):
    """Request body for starting a training run."""
    total_episodes: Optional[int] = Field(None, description="Override default episode count")
    batch_size: Optional[int] = Field(None, description="Override default batch size")
    eval_frequency: Optional[int] = Field(None, description="Override default eval frequency")
    checkpoint_frequency: Optional[int] = Field(None, description="Override default checkpoint frequency")


class TrainingStartResponse(BaseModel):
    """Response for training start."""
    status: str
    total_episodes: int
    message: str


def _run_training_sync(trainer):
    """Synchronous training wrapper for background execution."""
    global _training_status
    try:
        _training_status["state"] = "running"
        metrics = trainer.train()
        _training_status["state"] = "completed"
        _training_status["episode"] = len(metrics)
        _training_status["message"] = f"Training completed: {len(metrics)} episodes"
        logger.info(f"training background task completed: {len(metrics)} episodes")
    except Exception as exc:
        _training_status["state"] = "failed"
        _training_status["message"] = str(exc)
        logger.error(f"training background task failed: {exc}")


@training_router.post("/start", summary="Start SAC training run")
async def start_training(
    request: TrainingStartRequest,
    background_tasks: BackgroundTasks,
):
    """Start a new SAC training run as a background task."""
    global _trainer, _training_status

    if _training_status["state"] == "running":
        return AppResponse(
            response={"status": "already_running", "message": "Training is already in progress"}
        ).model_dump(mode="json")

    # Build trainer with optional overrides
    from src.service.training import create_trainer
    _trainer = create_trainer()

    if request.total_episodes is not None:
        _trainer.total_episodes = request.total_episodes
    if request.batch_size is not None:
        _trainer.batch_size = request.batch_size
    if request.eval_frequency is not None:
        _trainer.eval_freq = request.eval_frequency
    if request.checkpoint_frequency is not None:
        _trainer.checkpoint_freq = request.checkpoint_frequency

    _training_status = {
        "state": "running",
        "episode": 0,
        "total_episodes": _trainer.total_episodes,
        "message": "Training started",
    }

    # Run in background thread (CPU-bound training). FastAPI's BackgroundTasks
    # already runs sync callables in a worker thread, so no manual executor
    # wiring is needed.
    background_tasks.add_task(_run_training_sync, _trainer)

    logger.info(f"training started: {_trainer.total_episodes} episodes")
    return AppResponse(
        response=TrainingStartResponse(
            status="started",
            total_episodes=_trainer.total_episodes,
            message="Training started in background",
        ).model_dump()
    ).model_dump(mode="json")


@training_router.get("/status", summary="Get training status")
async def get_training_status():
    """Get the current training run status."""
    status = dict(_training_status)
    if _trainer is not None:
        metrics = _trainer.get_metrics()
        status["episodes_completed"] = len(metrics)
        status["buffer_size"] = _trainer.buffer.size
        if metrics:
            latest = metrics[-1]
            status["latest_reward"] = latest.get("episode_reward", 0)
            status["latest_steps"] = latest.get("episode_steps", 0)
    return AppResponse(response=status).model_dump(mode="json")


@training_router.post("/stop", summary="Stop training gracefully")
async def stop_training():
    """Request graceful training stop after current episode."""
    global _training_status

    if _trainer is None or _training_status["state"] != "running":
        return AppResponse(
            response={"status": "not_running", "message": "No training in progress"}
        ).model_dump(mode="json")

    _trainer.stop()
    _training_status["state"] = "stopping"
    _training_status["message"] = "Stop requested, finishing current episode"

    return AppResponse(
        response={"status": "stopping", "message": "Training will stop after current episode"}
    ).model_dump(mode="json")


@training_router.get("/metrics", summary="Get training metrics")
async def get_training_metrics():
    """Get the full training metrics history."""
    if _trainer is None:
        return AppResponse(
            response={"metrics": [], "message": "No training run yet"}
        ).model_dump(mode="json")

    metrics = _trainer.get_metrics()
    return AppResponse(
        response={
            "total_episodes": len(metrics),
            "metrics": metrics[-50:],  # Last 50 episodes to avoid huge responses
            "message": f"Showing last {min(50, len(metrics))} of {len(metrics)} episodes",
        }
    ).model_dump(mode="json")
