"""
OpenEnv HTTP server — uses the official openenv.core.create_app() factory.

Provides the full OpenEnv protocol:
  POST /reset       — reset, return initial observation
  POST /step        — take action, return next observation
  GET  /state       — current environment state
  GET  /health      — liveness probe
  GET  /schema      — action / observation schemas
  GET  /metadata    — environment metadata
  WS   /ws          — WebSocket persistent session
  POST /mcp         — MCP integration endpoint

The `app` module-level variable satisfies openenv.yaml:
  app: src.service.environment.openenv_server:app
"""

from openenv.core import create_app

from src.schemas.environment import (
    CustomerServiceAction,
    CustomerServiceObservation,
)
from src.service.business_tools import create_default_tool_executor
from src.service.data.query_repository import QueryRepository
from src.service.environment.customer_service_env import CustomerServiceEnvironment
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.llm_oracle import StubOracle
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator


def _build_env() -> CustomerServiceEnvironment:
    """Zero-arg factory: wire up all dependencies and return a fresh env instance."""
    repo = QueryRepository()
    em = EpisodeManager(query_repository=repo)
    ob = ObservationBuilder(episode_manager=em)
    rc = RewardCalculator()
    te = create_default_tool_executor()
    oracle = StubOracle()
    return CustomerServiceEnvironment(
        tool_executor=te,
        episode_manager=em,
        reward_calculator=rc,
        observation_builder=ob,
        llm_oracle=oracle,
    )


# ── Official OpenEnv app ─────────────────────────────────────────────────────
# create_app() registers:
#   POST /reset, POST /step, GET /state
#   GET  /health, GET /schema, GET /metadata
#   WS   /ws  (persistent WebSocket session)
#   POST /mcp (Model Context Protocol)
app = create_app(
    env=_build_env,
    action_cls=CustomerServiceAction,
    observation_cls=CustomerServiceObservation,
    env_name="rl-cas",
    max_concurrent_envs=4,
)
