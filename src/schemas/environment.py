"""
OpenEnv-compliant Pydantic models for the customer service RL environment.

Subclasses openenv.core.{Action, Observation, State} (version 0.2.3) as
required — no minimal replacements.
"""

from typing import Any, Dict, List, Optional

from pydantic import Field, field_validator

from openenv.core import Action, Observation, State

from src.core.constants import env_action_dim, query_intent_types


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
        description="Discrete action identifier (0–12)",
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

    Text/structured fields — agent-agnostic. An LLM reads these directly;
    no numeric encoding or embedding required.

    Inherited fields from openenv.core.Observation:
      done: bool
      reward: bool | int | float | None
      metadata: Dict[str, Any]
    """

    # Current query context
    query_text: str = Field(default="", description="Raw customer query text")
    category: str = Field(default="unknown", description="Classified intent category")
    customer_tier: str = Field(default="bronze", description="bronze | silver | gold")
    urgency: float = Field(default=0.0, ge=0.0, le=1.0, description="Normalised urgency [0,1]")

    # Episode progress
    step_count: int = Field(default=0, description="Current step number (0-indexed)")
    max_steps: int = Field(default=15, description="Maximum steps per episode")

    # Tool history
    tools_invoked: List[str] = Field(
        default_factory=list,
        description="Names of tools called so far this episode",
    )
    tool_results: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Results returned by each tool invocation",
    )

    # Available actions — lets any agent know what it can do
    available_actions: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="List of {id, type, name} dicts for all valid actions",
    )

    # Error / ID context
    last_action_error: Optional[str] = Field(
        default=None,
        description="Error message from the last action, or null if none",
    )
    ids_present: Dict[str, bool] = Field(
        default_factory=dict,
        description="Which structured IDs (order_id, tracking_id, …) were found in the query",
    )

    # Resolution state
    resolution_status: str = Field(
        default="in_progress",
        description="in_progress | resolved | escalated | routed",
    )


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
    resolution_status: str = "in_progress"
    escalation_reason: str = ""
    required_tools: List[str] = Field(default_factory=list)
    last_action_error: Optional[str] = None
    pending_oracle_advice: Optional[int] = None
    oracle_consult_count: int = 0

