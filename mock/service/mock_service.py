"""
MockService — thin orchestration layer between API routes and MockDataFactory.
Mirrors the service-layer pattern in src/service/:
  - logs entry and result via the mock logger
  - wraps unexpected errors in MockUncheckedException
  - exposes a module-level singleton `mock_service`
"""

from starlette import status

from mock import logger
from mock.utilities.mock_data_factory import mock_factory
from mock.expection.exception_handling import MockUncheckedException
from mock.core.enums import MockExceptionMessages
from mock.schemas.orders import OrderResponse
from mock.schemas.refunds import RefundRequest, RefundResponse
from mock.schemas.customers import CustomerResponse
from mock.schemas.auth import AuthResetRequest, AuthResetResponse
from mock.schemas.logistics import ShipmentResponse
from mock.schemas.inventory import InventoryResponse
from mock.schemas.kb_search import KBSearchRequest, KBSearchResponse


class MockService:
    def __init__(self):
        self.factory = mock_factory

    # ── Orders ────────────────────────────────────────────────────────────────

    def get_order(self, order_id: str) -> OrderResponse:
        try:
            logger.info(f"get_order: {order_id}")
            result = self.factory.generate_order(order_id)
            logger.info(f"get_order success | order_id={order_id} status={result.status} total={result.total}")
            return result
        except Exception as e:
            raise MockUncheckedException(
                class_name=self.__class__.__name__,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=MockExceptionMessages.MOCK_DATA_GENERATION_FAILED,
                error=str(e),
            )

    # ── Refunds ───────────────────────────────────────────────────────────────

    def create_refund(self, request: RefundRequest) -> RefundResponse:
        try:
            logger.info(f"create_refund: order_id={request.order_id} reason={request.reason}")
            result = self.factory.generate_refund(
                order_id=request.order_id,
                reason=request.reason,
                amount=request.amount,
            )
            logger.info(f"create_refund success | refund_id={result.refund_id} amount={result.amount} status={result.status}")
            return result
        except Exception as e:
            raise MockUncheckedException(
                class_name=self.__class__.__name__,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=MockExceptionMessages.REFUND_PROCESSING_FAILED,
                error=str(e),
            )

    # ── Customers ─────────────────────────────────────────────────────────────

    def get_customer(self, customer_id: str) -> CustomerResponse:
        try:
            logger.info(f"get_customer: {customer_id}")
            result = self.factory.generate_customer(customer_id)
            logger.info(f"get_customer success | customer_id={customer_id} tier={result.tier}")
            return result
        except Exception as e:
            raise MockUncheckedException(
                class_name=self.__class__.__name__,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=MockExceptionMessages.CUSTOMER_NOT_FOUND,
                customer_id=customer_id,
            )

    # ── Auth reset ────────────────────────────────────────────────────────────

    def reset_auth(self, request: AuthResetRequest) -> AuthResetResponse:
        try:
            logger.info(f"reset_auth: email={request.email} type={request.reset_type}")
            result = self.factory.generate_auth_reset(
                email=request.email,
                reset_type=request.reset_type,
            )
            logger.info(f"reset_auth success | email={request.email} token={result.reset_token}")
            return result
        except Exception as e:
            raise MockUncheckedException(
                class_name=self.__class__.__name__,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=MockExceptionMessages.AUTH_RESET_FAILED,
                error=str(e),
            )

    # ── Logistics / Shipments ─────────────────────────────────────────────────

    def get_shipment(self, tracking_id: str) -> ShipmentResponse:
        try:
            logger.info(f"get_shipment: {tracking_id}")
            result = self.factory.generate_shipment(tracking_id)
            logger.info(f"get_shipment success | tracking_id={tracking_id} status={result.status} carrier={result.carrier}")
            return result
        except Exception as e:
            raise MockUncheckedException(
                class_name=self.__class__.__name__,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=MockExceptionMessages.SHIPMENT_NOT_FOUND,
                tracking_id=tracking_id,
            )

    # ── Inventory ─────────────────────────────────────────────────────────────

    def get_inventory(self, product_id: str) -> InventoryResponse:
        try:
            logger.info(f"get_inventory: {product_id}")
            result = self.factory.generate_inventory(product_id)
            logger.info(f"get_inventory success | product_id={product_id} in_stock={result.in_stock} qty={result.quantity}")
            return result
        except Exception as e:
            raise MockUncheckedException(
                class_name=self.__class__.__name__,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=MockExceptionMessages.PRODUCT_NOT_FOUND,
                product_id=product_id,
            )

    # ── KB Search ─────────────────────────────────────────────────────────────

    def search_kb(self, request: KBSearchRequest) -> KBSearchResponse:
        try:
            logger.info(f"search_kb: query='{request.query}' top_k={request.top_k}")
            result = self.factory.search_kb(query=request.query, top_k=request.top_k)
            logger.info(f"search_kb success | found={len(result.articles)} articles")
            return result
        except Exception as e:
            raise MockUncheckedException(
                class_name=self.__class__.__name__,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=MockExceptionMessages.KB_SEARCH_FAILED,
                error=str(e),
            )


# Module-level singleton — imported directly by all route files
mock_service = MockService()
