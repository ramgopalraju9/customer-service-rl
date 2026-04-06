"""
BaseTool — abstract interface for business service integrations.

Design
------
Concrete tools only declare three things:
  1. `tool_name`   — unique registry key.
  2. `build_http`  — given an episode context dict, return the (method, path,
                     json_body) triple describing the HTTP call to the mock
                     enterprise backend.
  3. `validate_context` (optional) — whether the context is usable; defaults
                     to True because StateManager always provides fallback IDs.

The base class does all HTTP mechanics once: send via a shared `requests`
session, raise on non-2xx, unwrap the `AppResponse.response` envelope, and
return a `ToolResponse`. Network / HTTP errors propagate up so the
`ToolExecutor` can apply its retry policy uniformly.
"""

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import requests
from pydantic import BaseModel, Field


class ToolRequest(BaseModel):
    """Input envelope for a tool invocation."""
    context: Dict[str, Any]
    timeout: Optional[float] = 5.0


class ToolResponse(BaseModel):
    """Normalised output of any tool."""
    success: bool
    data: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    execution_time_ms: float = 0.0


class BaseTool(ABC):
    """
    Abstract base for HTTP-backed business tools.

    Args:
        session:  A shared requests.Session owned by the ToolExecutor.
        base_url: Fully-qualified base URL (scheme + host + mock prefix).
                  Example: 'http://localhost:8000/rl-cas'
    """

    def __init__(self, session: requests.Session, base_url: str):
        self.session = session
        self.base_url = base_url.rstrip("/")

    # ── Subclass contract ────────────────────────────────────────────────

    @property
    @abstractmethod
    def tool_name(self) -> str:
        """Unique name this tool registers under (e.g. 'invoke_order_service')."""

    @abstractmethod
    def build_http(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        """
        Translate an episode context into an HTTP call.

        Returns:
            (method, path, json_body)
            - method:    'GET' | 'POST' | ...
            - path:      URL path starting with '/', appended to base_url
            - json_body: dict for POST/PUT/PATCH, or None for GET/DELETE
        """

    def validate_context(self, context: Dict[str, Any]) -> bool:
        """Optional pre-flight check. Default: always valid."""
        return True

    def missing_ids(self, context: Dict[str, Any]) -> list:
        """Return names of IDs this tool needs but that are missing from the query."""
        return []

    # ── Shared HTTP execution ────────────────────────────────────────────

    def execute(self, request: ToolRequest) -> ToolResponse:
        """
        Perform the HTTP call. Raises on transport/HTTP errors (the
        ToolExecutor catches and applies retries).
        """
        start = time.time()
        method, path, body = self.build_http(request.context)
        url = self.base_url + path

        resp = self.session.request(
            method=method,
            url=url,
            json=body,
            timeout=request.timeout,
        )
        resp.raise_for_status()

        payload = resp.json()
        # Mock server responses are wrapped as {"response": {...}, "faults": null}
        data = (
            payload.get("response")
            if isinstance(payload, dict) and "response" in payload
            else payload
        )
        if not isinstance(data, dict):
            data = {"payload": data}

        return ToolResponse(
            success=True,
            data=data,
            execution_time_ms=(time.time() - start) * 1000,
        )
