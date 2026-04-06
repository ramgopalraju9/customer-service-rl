import asyncio
import random

from fastapi import Request

from mock.api import orders_router
from mock.service.mock_service import mock_service
from mock.schemas.api_response import AppResponse
from mock import logger


@orders_router.get("/{order_id}", summary="Get order details")
async def get_order(order_id: str, request: Request):
    await asyncio.sleep(random.uniform(0.05, 0.2))
    logger.info(f"GET /orders/{order_id}")
    result = mock_service.get_order(order_id)
    return AppResponse(response=result).model_dump(mode="json")
