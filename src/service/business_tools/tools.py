"""
Concrete business tool implementations.

Seven BaseTool subclasses — one per mock backend service. Each tool only
defines `tool_name` and `build_http(context)`. All HTTP mechanics and
response normalisation happen in BaseTool.execute().

Context dict (populated by StateManager.get_context()):
    extracted_ids : {order_id, tracking_id, customer_id, product_id, email}
    query_text    : str
    query_category: str
"""

from typing import Any, Dict, Optional, Tuple

from src.service.business_tools.base_tool import BaseTool


# ─── GET endpoints ────────────────────────────────────────────────────────────


class OrderService(BaseTool):
    """GET /orders/{order_id}"""

    @property
    def tool_name(self) -> str:
        return "invoke_order_service"

    def validate_context(self, context: Dict[str, Any]) -> bool:
        return context.get("ids_present", {}).get("order_id", True)

    def missing_ids(self, context: Dict[str, Any]) -> list:
        return ["order_id"] if not self.validate_context(context) else []

    def build_http(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        order_id = context["extracted_ids"]["order_id"]
        return "GET", f"/orders/{order_id}", None


class CustomerService(BaseTool):
    """GET /customers/{customer_id}"""

    @property
    def tool_name(self) -> str:
        return "invoke_customer_service"

    def build_http(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        customer_id = context["extracted_ids"]["customer_id"]
        return "GET", f"/customers/{customer_id}", None


class LogisticsService(BaseTool):
    """GET /shipments/{tracking_id}"""

    @property
    def tool_name(self) -> str:
        return "invoke_logistics_service"

    def validate_context(self, context: Dict[str, Any]) -> bool:
        return context.get("ids_present", {}).get("tracking_id", True)

    def missing_ids(self, context: Dict[str, Any]) -> list:
        return ["tracking_id"] if not self.validate_context(context) else []

    def build_http(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        tracking_id = context["extracted_ids"]["tracking_id"]
        return "GET", f"/shipments/{tracking_id}", None


class InventoryService(BaseTool):
    """GET /products/{product_id}/stock"""

    @property
    def tool_name(self) -> str:
        return "invoke_inventory_service"

    def validate_context(self, context: Dict[str, Any]) -> bool:
        return context.get("ids_present", {}).get("product_id", True)

    def missing_ids(self, context: Dict[str, Any]) -> list:
        return ["product_id"] if not self.validate_context(context) else []

    def build_http(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        product_id = context["extracted_ids"]["product_id"]
        return "GET", f"/products/{product_id}/stock", None


# ─── POST endpoints ──────────────────────────────────────────────────────────


class RefundService(BaseTool):
    """POST /refunds/  body: {order_id, reason}

    Write operation — requires an order_id. Intent validation is handled
    by the reward calculator (irrelevant-tool penalty), not here.
    """

    @property
    def tool_name(self) -> str:
        return "invoke_refund_service"

    def validate_context(self, context: Dict[str, Any]) -> bool:
        return context.get("ids_present", {}).get("order_id", True)

    def missing_ids(self, context: Dict[str, Any]) -> list:
        if not self.validate_context(context):
            return ["order_id"]
        return []

    def build_http(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        order_id = context["extracted_ids"]["order_id"]
        return "POST", "/refunds/", {
            "order_id": order_id,
            "reason": f"Refund requested for query: {context.get('query_category', 'unknown')}",
        }


class AuthService(BaseTool):
    """POST /auth/reset  body: {email, reset_type}

    Write operation — triggers a password reset. Intent validation is
    handled by the reward calculator (irrelevant-tool penalty), not here.
    """

    @property
    def tool_name(self) -> str:
        return "invoke_auth_service"

    def build_http(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        email = context["extracted_ids"]["email"]
        return "POST", "/auth/reset", {
            "email": email,
            "reset_type": "password",
        }


class KnowledgeBaseService(BaseTool):
    """POST /kb/search  body: {query, top_k}"""

    @property
    def tool_name(self) -> str:
        return "invoke_knowledge_base"

    def build_http(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        return "POST", "/kb/search", {
            "query": context.get("query_text", ""),
            "top_k": 3,
        }
