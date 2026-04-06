""" Mock exception message enums — mirrors src/core/enums.py """

from enum import Enum


class MockExceptionMessages(Enum):
    ORDER_NOT_FOUND             = "Order not found: {order_id}"
    CUSTOMER_NOT_FOUND          = "Customer not found: {customer_id}"
    SHIPMENT_NOT_FOUND          = "Shipment not found: {tracking_id}"
    PRODUCT_NOT_FOUND           = "Product not found: {product_id}"
    REFUND_PROCESSING_FAILED    = "Refund processing failed: {error}"
    AUTH_RESET_FAILED           = "Auth reset failed: {error}"
    KB_SEARCH_FAILED            = "Knowledge base search failed: {error}"
    MOCK_DATA_GENERATION_FAILED = "Mock data generation failed: {error}"
    INTERNAL_SERVER_ERROR       = "Internal server error: {error}"
