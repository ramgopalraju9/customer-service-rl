"""
Orchestration package — SAC-primary LangGraph workflow.

The SAC policy is the PRIMARY action selector at inference. The OpenAI engine
has three narrow support roles:
  1. Triage (classify_category) — classify query → correct SAC env setup.
  2. In-env oracle              — called only when SAC selects action 12
     (consult_llm); advice is surfaced as a one-hot hint; SAC decides.
  3. Response synthesis         — composes customer-facing answer from
     the tool results gathered by the SAC policy.

Usage:
    from src.service.orchestration import create_orchestration_pipeline

    workflow = create_orchestration_pipeline(checkpoint_path="checkpoints/sac_final.pt")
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
from src.service.environment.llm_oracle import OpenAILLMOracle
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator
from src.service.training.sac_agent import SACAgent
from src.core.constants import openai_embedding_model, openai_base_url


def create_orchestration_pipeline(checkpoint_path: str):
    """
    Factory: wire up the SAC-primary orchestration pipeline.

    Architecture:
        OpenAIDecisionEngine → triage (classify_category only) + oracle (action 12 only)
        SACAgent             → PRIMARY action selector at every step
        OpenAIDecisionEngine → synthesis (final customer reply)

    Raises RuntimeError if the embedding encoder falls back to TF-IDF — the SAC
    policy was trained on OpenAI text-embedding-3-small vectors and will produce
    out-of-distribution observations with any other encoder.

    Args:
        checkpoint_path: Path to a trained SAC checkpoint (.pt file).

    Returns:
        Compiled LangGraph workflow ready to .invoke()
    """
    if not checkpoint_path:
        raise ValueError(
            "create_orchestration_pipeline requires checkpoint_path: "
            "the SAC-primary pipeline cannot run without a trained SAC agent"
        )

    # Data layer
    query_repo = QueryRepository()
    episode_manager = EpisodeManager(query_repository=query_repo)

    # ── Embedding mode assertion ──────────────────────────────────────────────
    # The SAC was trained on OpenAI text-embedding-3-small (256-dim) vectors.
    # If the encoder silently fell back to TF-IDF (API key missing, wrong URL,
    # network issue at startup), the SAC will see out-of-distribution
    # observations and misfire. We fail loudly here rather than silently.
    if episode_manager.mode != "openai":
        raise RuntimeError(
            f"EpisodeManager is using embedding mode '{episode_manager.mode}' "
            f"but the SAC policy was trained on OpenAI text-embedding-3-small "
            f"(256-dim) vectors. A TF-IDF encoder will cause distribution shift "
            f"and wrong action selection. "
            f"Check: OPENAI_API_KEY is set, API_BASE_URL ('{openai_base_url}') "
            f"is reachable, and the model '{openai_embedding_model}' supports "
            f"the 'dimensions' parameter."
        )
    logger.info(
        f"Embedding check PASSED — mode=openai, "
        f"model={openai_embedding_model}, base_url={openai_base_url or 'default'}"
    )

    # Environment components
    observation_builder = ObservationBuilder(episode_manager=episode_manager)
    reward_calculator = RewardCalculator()
    tool_executor = create_default_tool_executor()

    # Single shared OpenAI engine — classify_category (triage) + oracle
    # (action 12 consult_llm) + synthesize_answer (final reply).
    llm_engine = OpenAIDecisionEngine()
    llm_oracle = OpenAILLMOracle(llm_engine)

    # Environment — oracle injected so action 12 (consult_llm) works.
    env = CustomerServiceEnvironment(
        tool_executor=tool_executor,
        episode_manager=episode_manager,
        reward_calculator=reward_calculator,
        observation_builder=observation_builder,
        llm_oracle=llm_oracle,
    )

    # Trained SAC policy — the PRIMARY action selector at every step.
    sac_agent = SACAgent.from_checkpoint(checkpoint_path)

    # Build and compile the workflow
    return create_workflow(sac_agent=sac_agent, env=env, llm_engine=llm_engine)
