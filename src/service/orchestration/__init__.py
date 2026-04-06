"""
Orchestration package — Policy-primary LangGraph workflow.

The SAC policy is the primary decider at inference. Gemini has two roles
inside the pipeline:
  1. In-env oracle — called only when the policy selects action 12
     (consult_llm), so the trained agent can delegate ambiguous queries.
  2. Response synthesis — composes the customer-facing answer at the end of
     the episode from the tool results gathered by the policy.

Usage:
    from src.service.orchestration import create_orchestration_pipeline

    workflow = create_orchestration_pipeline(checkpoint_path="checkpoints/sac_final.pt")
    result = workflow.invoke({
        "query_text": "Where is my order ORD-12345?",
        "customer_tier": "gold",
    })
"""

from src.service.orchestration.gemini_engine import GeminiDecisionEngine
from src.service.orchestration.workflow import create_workflow, WorkflowState

from src.service.business_tools import create_default_tool_executor
from src.service.data.query_repository import QueryRepository
from src.service.environment.customer_service_env import CustomerServiceEnvironment
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.llm_oracle import GeminiLLMOracle
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator
from src.service.training.sac_agent import SACAgent


def create_orchestration_pipeline(checkpoint_path: str):
    """
    Factory: wire up the policy-primary orchestration pipeline.

    Creates:
        SACAgent (loaded from checkpoint) ──┐
        GeminiDecisionEngine (oracle + synthesiser) ──┤
                                                      ├→ LangGraph Workflow
        Environment (with Gemini-backed oracle) ──────┘

    Args:
        checkpoint_path: Path to a trained SAC checkpoint. Required — the
            policy-primary pipeline has no sensible fallback when there is
            no trained policy.

    Returns:
        Compiled LangGraph workflow ready to .invoke()
    """
    if not checkpoint_path:
        raise ValueError(
            "create_orchestration_pipeline requires checkpoint_path: "
            "the policy-primary pipeline cannot run without a trained SAC agent"
        )

    # Data layer
    query_repo = QueryRepository()
    episode_manager = EpisodeManager(query_repository=query_repo)

    # Environment components
    observation_builder = ObservationBuilder(episode_manager=episode_manager)
    reward_calculator = RewardCalculator()
    tool_executor = create_default_tool_executor()

    # Single shared Gemini engine — one for the in-env oracle, one for the
    # workflow's synthesis step. Creating it once avoids duplicate API clients.
    gemini_engine = GeminiDecisionEngine()
    llm_oracle = GeminiLLMOracle(gemini_engine)

    # Environment — oracle injected so action 12 (consult_llm) works.
    env = CustomerServiceEnvironment(
        tool_executor=tool_executor,
        episode_manager=episode_manager,
        reward_calculator=reward_calculator,
        observation_builder=observation_builder,
        llm_oracle=llm_oracle,
    )

    # Trained policy — the primary decider at inference.
    sac_agent = SACAgent.from_checkpoint(checkpoint_path)

    # Build and compile the workflow
    return create_workflow(sac_agent=sac_agent, env=env, gemini_engine=gemini_engine)
