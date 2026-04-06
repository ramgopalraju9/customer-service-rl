"""
Training package — SAC pipeline for the customer service RL environment.

Usage:
    from src.service.training import create_trainer

    trainer = create_trainer()
    metrics = trainer.train()
"""

from src.core.constants import (
    sac_buffer_capacity,
    env_observation_dim,
)
from src.service.business_tools import create_default_tool_executor
from src.service.data.query_repository import QueryRepository
from src.service.environment.customer_service_env import CustomerServiceEnvironment
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.llm_oracle import (
    GeminiLLMOracle,
    ProbabilisticOracle,
    StubOracle,
)
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator
from src.service.training.replay_buffer import ReplayBuffer
from src.service.training.sac_agent import SACAgent
from src.service.training.trainer import Trainer


def create_trainer(gemini_oracle_prob: float = 0.1) -> Trainer:
    """
    Factory: wire up the complete training pipeline.

    Creates and connects:
        QueryRepository → EpisodeManager → ObservationBuilder ──┐
        RewardCalculator ───────────────────────────────────────┤
        ToolExecutor ───────────────────────────────────────────┤
        LLMOracle (stub + gemini mix) ──────────────────────────┤
                                                                ├→ Environment → Trainer
        ReplayBuffer ───────────────────────────────────────────┤
        SACAgent ───────────────────────────────────────────────┘

    Args:
        gemini_oracle_prob: Fraction of consult_llm calls during training
            that hit real Gemini. The rest use a cheap deterministic stub.
            Keeps wall-clock training feasible while still exposing the
            policy to realistic LLM noise.

    Returns:
        Fully-configured Trainer ready to call .train()
    """
    # Data layer
    query_repo = QueryRepository()
    episode_manager = EpisodeManager(query_repository=query_repo)

    # Environment components
    observation_builder = ObservationBuilder(episode_manager=episode_manager)
    reward_calculator = RewardCalculator()
    tool_executor = create_default_tool_executor()

    # Training-time oracle: stub most of the time, real Gemini occasionally.
    # Gemini is wrapped lazily so tests that never call consult_llm pay no
    # API cost. If gemini_oracle_prob==0, we skip the Gemini engine entirely.
    stub_oracle = StubOracle()
    if gemini_oracle_prob > 0:
        from src.service.orchestration.gemini_engine import GeminiDecisionEngine
        gemini_engine = GeminiDecisionEngine()
        gemini_oracle = GeminiLLMOracle(gemini_engine)
        training_oracle = ProbabilisticOracle(
            gemini_oracle=gemini_oracle,
            stub_oracle=stub_oracle,
            gemini_prob=gemini_oracle_prob,
        )
    else:
        training_oracle = stub_oracle

    # Environment
    env = CustomerServiceEnvironment(
        tool_executor=tool_executor,
        episode_manager=episode_manager,
        reward_calculator=reward_calculator,
        observation_builder=observation_builder,
        llm_oracle=training_oracle,
    )

    # Agent
    agent = SACAgent()

    # Replay buffer
    replay_buffer = ReplayBuffer(
        capacity=sac_buffer_capacity,
        observation_dim=env_observation_dim,
    )

    # Trainer
    return Trainer(
        env=env,
        agent=agent,
        replay_buffer=replay_buffer,
    )
