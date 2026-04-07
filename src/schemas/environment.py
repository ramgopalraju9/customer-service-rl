"""
OpenEnv-compliant Pydantic models for the customer service RL environment.

Subclasses openenv.core.{Action, Observation, State} (version 0.2.3) as
required — no minimal replacements.
"""

from typing import List, Optional

import numpy as np
from pydantic import Field, field_validator

from openenv.core import Action, Observation, State

from src.core.constants import (
    env_action_dim,
    env_observation_dim,
    obs_query_embedding_dim,
    obs_tools_invoked_dim,
    obs_tool_result_status_dim,
    obs_customer_tier_dim,
    obs_context_features_dim,
    obs_category_encoding_dim,
    obs_oracle_advice_dim,
    obs_last_tool_failed_dim,
    obs_ids_present_dim,
)


class CustomerServiceAction(Action):
    """
    Discrete action in the customer service environment.

    Action space (13 discrete actions):
      0 – 6   business tool invocations
      7 – 11  terminal actions (resolve / route / escalate)
      12      meta action — consult_llm (delegate next decision to LLM oracle)

    Inherited fields from openenv.core.Action:
      metadata: Dict[str, Any]
    """

    action_id: int = Field(
        ...,
        ge=0,
        le=env_action_dim - 1,
        description="Discrete action identifier",
    )

    @field_validator("action_id")
    @classmethod
    def _validate_action_id(cls, v: int) -> int:
        if not 0 <= v <= env_action_dim - 1:
            raise ValueError(
                f"action_id must be in [0, {env_action_dim - 1}], got {v}"
            )
        return v


class CustomerServiceObservation(Observation):
    """
    Observation returned by reset() and step().

    307-dimensional continuous vector assembled from 13 sub-fields:
      query_embedding        : 256 (open AI)
      tools_invoked          : 7   (binary per-tool indicator)
      tool_result_status     : 7   (per-tool: -1 fail / 0 uncalled / 1 success)
      step_number            : 1   (normalised to [0, 1])
      urgency_level          : 1   (normalised)
      customer_tier_encoding : 3   (one-hot bronze/silver/gold)
      tool_result_count      : 1   (normalised)
      resolution_confidence  : 1   (required_tools_called / required_tools)
      context_features       : 4
      category_encoding      : 8   (one-hot over 8 query intent types)
      oracle_advice          : 12  (one-hot over actions 0-11; zero unless
                                    the previous step was consult_llm)
      last_tool_failed       : 1   (1.0 if last tool call returned success=false)
      ids_present            : 5   (binary: order_id, tracking_id, customer_id,
                                    product_id, email found in query text)

    Inherited fields from openenv.core.Observation:
      done: bool
      reward: bool | int | float | None
      metadata: Dict[str, Any]
    """

    query_embedding: List[float] = Field(
        default_factory=lambda: [0.0] * obs_query_embedding_dim,
        min_length=obs_query_embedding_dim,
        max_length=obs_query_embedding_dim,
    )
    tools_invoked: List[float] = Field(
        default_factory=lambda: [0.0] * obs_tools_invoked_dim,
        min_length=obs_tools_invoked_dim,
        max_length=obs_tools_invoked_dim,
    )
    tool_result_status: List[float] = Field(
        default_factory=lambda: [0.0] * obs_tool_result_status_dim,
        min_length=obs_tool_result_status_dim,
        max_length=obs_tool_result_status_dim,
    )
    step_number: float = Field(default=0.0, ge=0.0, le=1.0)
    urgency_level: float = Field(default=0.0, ge=0.0, le=1.0)
    customer_tier_encoding: List[float] = Field(
        default_factory=lambda: [1.0, 0.0, 0.0],
        min_length=obs_customer_tier_dim,
        max_length=obs_customer_tier_dim,
    )
    tool_result_count: float = Field(default=0.0, ge=0.0, le=1.0)
    resolution_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    context_features: List[float] = Field(
        default_factory=lambda: [0.0] * obs_context_features_dim,
        min_length=obs_context_features_dim,
        max_length=obs_context_features_dim,
    )
    category_encoding: List[float] = Field(
        default_factory=lambda: [0.0] * obs_category_encoding_dim,
        min_length=obs_category_encoding_dim,
        max_length=obs_category_encoding_dim,
    )
    oracle_advice: List[float] = Field(
        default_factory=lambda: [0.0] * obs_oracle_advice_dim,
        min_length=obs_oracle_advice_dim,
        max_length=obs_oracle_advice_dim,
    )
    last_tool_failed: List[float] = Field(
        default_factory=lambda: [0.0] * obs_last_tool_failed_dim,
        min_length=obs_last_tool_failed_dim,
        max_length=obs_last_tool_failed_dim,
    )
    ids_present: List[float] = Field(
        default_factory=lambda: [0.0] * obs_ids_present_dim,
        min_length=obs_ids_present_dim,
        max_length=obs_ids_present_dim,
    )

    def to_numpy(self) -> np.ndarray:
        """Flatten into a single (env_observation_dim,) float32 vector."""
        arr = np.concatenate(
            [
                np.asarray(self.query_embedding, dtype=np.float32),
                np.asarray(self.tools_invoked, dtype=np.float32),
                np.asarray(self.tool_result_status, dtype=np.float32),
                np.asarray([self.step_number], dtype=np.float32),
                np.asarray([self.urgency_level], dtype=np.float32),
                np.asarray(self.customer_tier_encoding, dtype=np.float32),
                np.asarray([self.tool_result_count], dtype=np.float32),
                np.asarray([self.resolution_confidence], dtype=np.float32),
                np.asarray(self.context_features, dtype=np.float32),
                np.asarray(self.category_encoding, dtype=np.float32),
                np.asarray(self.oracle_advice, dtype=np.float32),
                np.asarray(self.last_tool_failed, dtype=np.float32),
                np.asarray(self.ids_present, dtype=np.float32),
            ]
        )
        assert arr.shape == (env_observation_dim,), (
            f"observation shape {arr.shape} != expected ({env_observation_dim},)"
        )
        return arr


class CustomerServiceState(State):
    """
    Internal episode state surfaced via Environment.state property.

    Inherited fields from openenv.core.State:
      episode_id: Optional[str]
      step_count: int
    """

    query_text: str = ""
    query_category: str = "unknown"
    customer_tier: str = "bronze"
    urgency_score: float = 0.0
    tools_invoked_names: List[str] = Field(default_factory=list)
    tool_results: List[dict] = Field(default_factory=list)
    resolution_status: str = "in_progress"  # in_progress | resolved | escalated | routed
    escalation_reason: str = ""
    required_tools: List[str] = Field(default_factory=list)
    # Oracle (consult_llm) tracking — exposed for trace/debug. pending_oracle_advice
    # holds the LLM-suggested action id (0–11) queued for the NEXT observation
    # after an action_id=12 step; cleared once the policy has consumed it.
    pending_oracle_advice: Optional[int] = None
    oracle_consult_count: int = 0