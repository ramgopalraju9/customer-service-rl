"""
Orchestration package — LLM-primary LangGraph workflow.

The OpenAI engine (via OpenAIDecisionEngine) is the PRIMARY action selector:
  1. Triage (classify_category) — classify query into one of 8 categories.
  2. LLM Rollout (decide)       — select action_id at every step.
  3. Response synthesis         — composes customer-facing answer from tool results.

No SAC agent or numeric embeddings are required.

Usage:
    from src.service.orchestration import create_orchestration_pipeline

    workflow = create_orchestration_pipeline()
    result = workflow.invoke({
        "query_text": "Where is my order ORD-12345?",
        "customer_tier": "gold",
    })
"""

from src import logger

from src.service.orchestration.openai_engine import OpenAIDecisionEngine
from src.service.orchestration.workflow import create_workflow, WorkflowState

from src.service.business_tools import create_default_tool_executor
from src.service.data.query_repository import QueryRepository
from src.service.environment.customer_service_env import CustomerServiceEnvironment
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.llm_oracle import StubOracle
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator


def create_orchestration_pipeline(**_kwargs):
    """
    Factory: wire up the LLM-primary orchestration pipeline.

    Architecture:
        OpenAIDecisionEngine → triage (classify_category) + decide (every step) + synthesis
        CustomerServiceEnvironment (no embeddings)

    Extra keyword args (e.g. checkpoint_path) are silently ignored for
    backward compatibility.

    Returns:
        Compiled LangGraph workflow ready to .invoke()
    """
    repo = QueryRepository()
    em = EpisodeManager(query_repository=repo)
    ob = ObservationBuilder()
    rc = RewardCalculator()
    te = create_default_tool_executor()
    oracle = StubOracle()

    env = CustomerServiceEnvironment(
        tool_executor=te,
        episode_manager=em,
        reward_calculator=rc,
        observation_builder=ob,
        llm_oracle=oracle,
    )

    llm_engine = OpenAIDecisionEngine()

    logger.info("create_orchestration_pipeline: LLM-primary workflow assembled")
    return create_workflow(env=env, llm_engine=llm_engine)
