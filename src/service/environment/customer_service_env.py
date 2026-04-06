"""
CustomerServiceEnvironment — the RL environment for customer service.

Concrete subclass of openenv.core.Environment (0.2.3). Implements the
Gym-style reset() / step() / state contract using dependency-injected
helpers for query sampling, tool execution, reward, and observation.
"""

from typing import Any, Optional
from uuid import uuid4

from starlette import status

from openenv.core import Environment

from src import logger
from src.core.constants import env_max_steps, action_registry
from src.core.enums import ExceptionMessages
from src.expection.exception_handling import UncheckedException
from src.schemas.environment import (
    CustomerServiceAction,
    CustomerServiceObservation,
    CustomerServiceState,
)
from src.schemas.query import QueryData
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.hackathon_logger import log_end, log_start, log_step
from src.service.environment.llm_oracle import LLMOracle
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.reward_calculator import RewardCalculator
from src.service.environment.state_manager import StateManager


class CustomerServiceEnvironment(
    Environment[
        CustomerServiceAction,
        CustomerServiceObservation,
        CustomerServiceState,
    ]
):
    """
    OpenEnv-compliant RL environment.

    Action space  : 12 discrete actions (see constants.action_registry)
    Observation   : env_observation_dim continuous vector (see constants)
    Termination   : terminal action (7–11), truncation at env_max_steps

    Tool executor is duck-typed: any object exposing
        execute(tool_name: str, context: dict, timeout: float | None) -> dict
    The real ToolExecutor is implemented in step 5 (business_tools module).
    """

    def __init__(
        self,
        tool_executor: Any,
        episode_manager: EpisodeManager,
        reward_calculator: RewardCalculator,
        observation_builder: ObservationBuilder,
        max_steps: int = env_max_steps,
        llm_oracle: Optional[LLMOracle] = None,
    ):
        super().__init__()
        self.tool_executor = tool_executor
        self.episode_manager = episode_manager
        self.reward_calculator = reward_calculator
        self.observation_builder = observation_builder
        self.max_steps = max_steps
        # Optional — required only if the policy ever selects action 12
        # (consult_llm). Training runs that disable the meta-action can pass
        # None for determinism and speed.
        self.llm_oracle = llm_oracle

        self._state_manager: Optional[StateManager] = None

    # ── Required OpenEnv API ─────────────────────────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        query: Optional[QueryData] = None,
        **kwargs: Any,
    ) -> CustomerServiceObservation:
        """
        Start a new episode and return the initial observation.

        Args:
            seed:       Optional RNG seed for reproducible query sampling.
            episode_id: Optional caller-supplied episode identifier.
            query:      Optional caller-supplied QueryData. When provided,
                        the environment uses this query verbatim and skips
                        random sampling from the training corpus — this is
                        the path used by the LangGraph demo workflow to
                        answer real user-submitted queries.
        """
        if query is not None:
            query_data = query
        else:
            query_data = self.episode_manager.sample_query(seed=seed)

        self._state_manager = StateManager(
            query_data=query_data,
            max_steps=self.max_steps,
            episode_id=episode_id or str(uuid4()),
        )

        observation = self.observation_builder.build(self._state_manager)
        observation.done = False
        observation.reward = 0.0
        observation.metadata = {
            "episode_id": self._state_manager.episode_id,
            "query_category": query_data.category,
            "customer_tier": query_data.customer_tier,
            "step": 0,
        }

        logger.info(
            f"episode {self._state_manager.episode_id} start "
            f"(category={query_data.category}, tier={query_data.customer_tier})"
        )
        log_start(
            episode_id=self._state_manager.episode_id,
            query_text=query_data.query_text,
            customer_tier=query_data.customer_tier,
            category=query_data.category,
        )
        return observation

    def step(
        self,
        action: CustomerServiceAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> CustomerServiceObservation:
        """Execute one environment step."""
        if self._state_manager is None:
            raise UncheckedException(
                class_name="CustomerServiceEnvironment",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=ExceptionMessages.INTERNAL_SERVER_ERROR,
                error="step() called before reset()",
            )

        action_type, action_name = action_registry[action.action_id]
        oracle_consulted = False
        oracle_advice_payload: Optional[dict] = None

        if action_type == "tool":
            tool_result = self.tool_executor.execute(
                tool_name=action_name,
                context=self._state_manager.get_context(),
                timeout=timeout_s,
            )
            self._state_manager.record_tool_invocation(action_name, tool_result)
            terminated = False
        elif action_type == "meta":
            # consult_llm — delegate the next decision to the LLM oracle.
            # The advice is stored on state and surfaced as a one-hot feature
            # in the NEXT observation; the policy still decides whether to
            # follow it. Consulting costs reward (reward_calculator).
            if self.llm_oracle is None:
                raise UncheckedException(
                    class_name="CustomerServiceEnvironment",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    exception_code=ExceptionMessages.INTERNAL_SERVER_ERROR,
                    error=(
                        "action consult_llm (12) selected but no llm_oracle "
                        "is injected into the environment"
                    ),
                )
            oracle_advice_payload = self.llm_oracle.suggest(self._state_manager.to_state())
            oracle_consulted = True
            # Record after (not before) so the current step's observation
            # does NOT surface the advice — only the next one.
            terminated = False
        else:  # terminal
            self._state_manager.record_terminal_action(action_name)
            terminated = True

        self._state_manager.increment_step()
        truncated = (not terminated) and (
            self._state_manager.step_count >= self.max_steps
        )

        reward = self.reward_calculator.compute(
            state_manager=self._state_manager,
            action_name=action_name,
            terminated=terminated,
            truncated=truncated,
        )

        # Build the observation for THIS step. At this point the oracle
        # advice (if any) has NOT yet been recorded, so oracle_advice will be
        # all-zeros for the consult_llm step itself — as intended.
        observation = self.observation_builder.build(self._state_manager)

        # Now stash the oracle advice so the NEXT build() call picks it up.
        if oracle_advice_payload is not None:
            self._state_manager.record_oracle_consult(
                suggested_action_id=int(oracle_advice_payload["action_id"]),
                reasoning=str(oracle_advice_payload.get("reasoning", "")),
            )

        observation.done = terminated or truncated
        observation.reward = reward
        observation.metadata = {
            "episode_id": self._state_manager.episode_id,
            "action_name": action_name,
            "action_type": action_type,
            "step": self._state_manager.step_count,
            "terminated": terminated,
            "truncated": truncated,
            "oracle_consulted": oracle_consulted,
            "oracle_advice": oracle_advice_payload,
        }

        log_step(
            episode_id=self._state_manager.episode_id,
            step=self._state_manager.step_count,
            action_id=action.action_id,
            action_name=action_name,
            action_type=action_type,
            reward=reward,
            oracle_consulted=oracle_consulted,
        )

        if observation.done:
            logger.info(
                f"episode {self._state_manager.episode_id} end "
                f"(status={self._state_manager.resolution_status}, "
                f"steps={self._state_manager.step_count}, "
                f"cum_reward={self._state_manager.cumulative_reward:.3f})"
            )
            log_end(
                episode_id=self._state_manager.episode_id,
                status=self._state_manager.resolution_status if terminated else "truncated",
                total_reward=self._state_manager.cumulative_reward,
                steps=self._state_manager.step_count,
                oracle_calls=self._state_manager.oracle_consult_count,
            )
        return observation

    @property
    def state(self) -> CustomerServiceState:
        """Return current environment state as an openenv.core.State subclass."""
        if self._state_manager is None:
            raise UncheckedException(
                class_name="CustomerServiceEnvironment",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=ExceptionMessages.INTERNAL_SERVER_ERROR,
                error="state accessed before reset()",
            )
        return self._state_manager.to_state()