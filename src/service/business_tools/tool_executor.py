"""
ToolExecutor — bridge between the RL environment and business tools.

Owns a shared requests.Session with connection pooling, dispatches tool
calls by name, and applies tenacity retry policy uniformly on network /
HTTP errors. Logical failures (4xx from mock) are NOT retried.

The environment calls:
    tool_executor.execute(tool_name, context, timeout) -> dict
"""

from typing import Dict, Optional

import requests
from requests.adapters import HTTPAdapter
from tenacity import (
    Retrying,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from src import logger
from src.core.constants import (
    mock_api_base_url,
    mock_api_prefix,
    mock_http_timeout_seconds,
    mock_http_max_retries,
    mock_http_pool_connections,
    mock_http_pool_maxsize,
)
from src.service.business_tools.base_tool import BaseTool, ToolRequest


class ToolExecutor:
    """
    Central dispatcher for business tool invocations.

    Args:
        base_url: Mock backend URL (e.g. 'http://localhost:8000').
        prefix:   API prefix (e.g. '/rl-cas').
        timeout:  Default request timeout in seconds.
        max_retries: Max retry attempts on transient errors.
    """

    def __init__(
        self,
        base_url: str = mock_api_base_url,
        prefix: str = mock_api_prefix,
        timeout: float = mock_http_timeout_seconds,
        max_retries: int = mock_http_max_retries,
    ):
        self.full_base_url = base_url.rstrip("/") + prefix
        self.default_timeout = timeout
        self.max_retries = max_retries

        # Shared session with connection pooling
        self.session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=mock_http_pool_connections,
            pool_maxsize=mock_http_pool_maxsize,
            max_retries=0,  # tenacity handles retries, not urllib3
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        self._tools: Dict[str, BaseTool] = {}

        logger.info(
            f"ToolExecutor initialised (base={self.full_base_url}, "
            f"pool={mock_http_pool_connections}, retries={max_retries})"
        )

    # ── Registration ─────────────────────────────────────────────────────

    def register_tool(self, tool: BaseTool) -> None:
        """Register a tool under its declared name."""
        self._tools[tool.tool_name] = tool
        logger.debug(f"registered tool: {tool.tool_name}")

    # ── Execution ────────────────────────────────────────────────────────

    def execute(
        self,
        tool_name: str,
        context: Dict,
        timeout: Optional[float] = None,
    ) -> Dict:
        """
        Execute a registered tool by name.

        Returns:
            dict with keys {success, data, error, execution_time_ms}
        """
        tool = self._tools.get(tool_name)
        if tool is None:
            logger.error(f"tool not registered: {tool_name}")
            return {
                "success": False,
                "data": {},
                "error": f"Unknown tool: {tool_name}",
                "execution_time_ms": 0.0,
            }

        # Pre-flight validation — tools can reject when required IDs are missing
        if not tool.validate_context(context):
            missing = tool.missing_ids(context)
            logger.warning(f"tool {tool_name}: missing required data: {missing}")
            return {
                "success": False,
                "data": {"missing_data": missing},
                "error": f"Cannot invoke {tool_name}: missing required information ({', '.join(missing)}). Please ask the customer to provide it.",
                "execution_time_ms": 0.0,
            }

        request = ToolRequest(
            context=context,
            timeout=self.default_timeout if timeout is None else timeout,
        )

        try:
            # Retryable execution — only network / HTTP transport errors
            retryer = Retrying(
                stop=stop_after_attempt(self.max_retries),
                wait=wait_exponential(multiplier=0.1, min=0.1, max=2.0),
                retry=retry_if_exception_type(requests.exceptions.RequestException),
                reraise=True,
            )
            response = retryer(tool.execute, request)
            return response.model_dump()

        except requests.exceptions.RequestException as exc:
            logger.error(f"tool {tool_name} failed after {self.max_retries} retries: {exc}")
            return {
                "success": False,
                "data": {},
                "error": str(exc),
                "execution_time_ms": 0.0,
            }
        except Exception as exc:
            logger.error(f"tool {tool_name} unexpected error: {exc}")
            return {
                "success": False,
                "data": {},
                "error": str(exc),
                "execution_time_ms": 0.0,
            }

    # ── Lifecycle ────────────────────────────────────────────────────────

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()
        logger.info("ToolExecutor session closed")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
