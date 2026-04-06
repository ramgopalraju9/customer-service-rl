"""Pydantic models for customer query datasets used by the RL environment."""

from typing import List
from pydantic import BaseModel, Field, field_validator

from src.core.constants import query_intent_types, tool_name_to_index


class QueryData(BaseModel):
    """
    A single customer query record used to seed one RL training episode.

    Fields
    ------
    query_text        : Raw natural-language customer utterance.
    category          : Intent label (one of constants.query_intent_types).
    customer_tier     : Customer tier (bronze | silver | gold) — drives
                        observation one-hot encoding.
    urgency_score     : Normalised urgency in [0, 1].
    required_tools    : Tool names the ideal policy should invoke before
                        terminating with resolve_query. Consumed by
                        RewardCalculator to judge resolution correctness.
    expected_resolution: Human-readable reference answer (debug-only).
    """

    query_text: str = Field(..., min_length=1)
    category: str
    customer_tier: str
    urgency_score: float = Field(..., ge=0.0, le=1.0)
    required_tools: List[str] = Field(default_factory=list)
    expected_resolution: str = ""

    @field_validator("category")
    @classmethod
    def _validate_category(cls, v: str) -> str:
        if v not in query_intent_types:
            raise ValueError(
                f"category must be one of {query_intent_types}, got '{v}'"
            )
        return v

    @field_validator("customer_tier")
    @classmethod
    def _validate_tier(cls, v: str) -> str:
        allowed = {"bronze", "silver", "gold"}
        if v not in allowed:
            raise ValueError(f"customer_tier must be one of {allowed}, got '{v}'")
        return v

    @field_validator("required_tools")
    @classmethod
    def _validate_required_tools(cls, v: List[str]) -> List[str]:
        unknown = [t for t in v if t not in tool_name_to_index]
        if unknown:
            raise ValueError(
                f"required_tools contains unknown tool(s): {unknown}. "
                f"Valid: {list(tool_name_to_index.keys())}"
            )
        return v


class QueryDataset(BaseModel):
    """Wrapper model used for JSON (de)serialisation of a query list."""

    queries: List[QueryData]