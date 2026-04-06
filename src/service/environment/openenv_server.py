"""
OpenEnv HTTP server — FastAPI transport for the CustomerServiceEnvironment.

Exposes the environment over HTTP so external agents can interact with it
using the OpenEnv protocol:

    POST /rl-cas/env/reset   — reset the environment, return initial obs
    POST /rl-cas/env/step    — take an action, return next obs
    GET  /rl-cas/env/state   — return current environment state

This is an additive framework-conformance layer. Both training and the
demo pipeline default to in-process env access; this transport is used
only when --http-env is passed.
"""

from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src import logger
from src.core.constants import api_prefix
from src.schemas.environment import CustomerServiceAction
from src.service.business_tools import create_default_tool_executor
from src.service.data.query_repository import QueryRepository
from src.service.environment.customer_service_env import CustomerServiceEnvironment
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.llm_oracle import StubOracle
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator


# ── Request / response models ────────────────────────────────────────────────


class ResetRequest(BaseModel):
    """Body for POST /env/reset."""
    query_text: Optional[str] = Field(None, description="Optional query text override")
    episode_id: Optional[str] = Field(None, description="Optional episode ID")


class StepRequest(BaseModel):
    """Body for POST /env/step."""
    action_id: int = Field(..., ge=0, le=12, description="Action ID (0-12)")


class ObservationResponse(BaseModel):
    """Serialised observation returned by reset/step."""
    observation: list  # flat float vector
    reward: Optional[float]
    done: bool
    metadata: dict


class StateResponse(BaseModel):
    """Current environment state."""
    query_text: str
    query_category: str
    customer_tier: str
    step_count: int
    resolution_status: str
    tools_invoked: list
    oracle_consult_count: int


# ── Singleton env ────────────────────────────────────────────────────────────

_env: Optional[CustomerServiceEnvironment] = None


def _get_env() -> CustomerServiceEnvironment:
    """Lazy-init a singleton env with a stub oracle (no Gemini cost)."""
    global _env
    if _env is None:
        repo = QueryRepository()
        em = EpisodeManager(query_repository=repo)
        ob = ObservationBuilder(episode_manager=em)
        rc = RewardCalculator()
        te = create_default_tool_executor()
        oracle = StubOracle()
        _env = CustomerServiceEnvironment(
            tool_executor=te,
            episode_manager=em,
            reward_calculator=rc,
            observation_builder=ob,
            llm_oracle=oracle,
        )
        logger.info("openenv_server: environment initialised")
    return _env


# ── FastAPI app ──────────────────────────────────────────────────────────────


def create_openenv_app() -> FastAPI:
    """Build and return the OpenEnv HTTP FastAPI app."""
    app = FastAPI(title="RL-CAS OpenEnv Server", version="1.0")

    @app.post(f"{api_prefix}/env/reset", response_model=ObservationResponse)
    async def reset(request: ResetRequest):
        env = _get_env()
        kwargs = {}
        if request.episode_id:
            kwargs["episode_id"] = request.episode_id
        obs = env.reset(**kwargs)
        return ObservationResponse(
            observation=obs.to_numpy().tolist(),
            reward=obs.reward,
            done=obs.done,
            metadata=obs.metadata,
        )

    @app.post(f"{api_prefix}/env/step", response_model=ObservationResponse)
    async def step(request: StepRequest):
        env = _get_env()
        action = CustomerServiceAction(action_id=request.action_id)
        obs = env.step(action)
        return ObservationResponse(
            observation=obs.to_numpy().tolist(),
            reward=obs.reward,
            done=obs.done,
            metadata=obs.metadata,
        )

    @app.get(f"{api_prefix}/env/state", response_model=StateResponse)
    async def get_state():
        env = _get_env()
        state = env.state
        return StateResponse(
            query_text=state.query_text,
            query_category=state.query_category,
            customer_tier=state.customer_tier,
            step_count=state.step_count,
            resolution_status=state.resolution_status,
            tools_invoked=list(state.tools_invoked_names),
            oracle_consult_count=state.oracle_consult_count,
        )

    @app.get(f"{api_prefix}/env/health")
    async def health():
        return {"status": "ok", "service": "rl-cas-openenv"}

    return app
