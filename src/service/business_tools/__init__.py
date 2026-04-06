"""
Business tools package — HTTP-backed service integrations.

Usage:
    from src.service.business_tools import create_default_tool_executor

    executor = create_default_tool_executor()
    result = executor.execute("invoke_order_service", context)
"""

from src.service.business_tools.tool_executor import ToolExecutor
from src.service.business_tools.tools import (
    OrderService,
    RefundService,
    CustomerService,
    AuthService,
    LogisticsService,
    InventoryService,
    KnowledgeBaseService,
)


def create_default_tool_executor() -> ToolExecutor:
    """
    Factory: create a ToolExecutor with all 7 business tools registered.

    Returns a ready-to-use executor wired to the mock backend using
    constants from src.core.constants.
    """
    executor = ToolExecutor()

    # All tools share the executor's session and base URL
    all_tools = [
        OrderService(executor.session, executor.full_base_url),
        RefundService(executor.session, executor.full_base_url),
        CustomerService(executor.session, executor.full_base_url),
        AuthService(executor.session, executor.full_base_url),
        LogisticsService(executor.session, executor.full_base_url),
        InventoryService(executor.session, executor.full_base_url),
        KnowledgeBaseService(executor.session, executor.full_base_url),
    ]

    for tool in all_tools:
        executor.register_tool(tool)

    return executor
