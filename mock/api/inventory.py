import asyncio
import random

from fastapi import Request

from mock.api import inventory_router
from mock.service.mock_service import mock_service
from mock.schemas.api_response import AppResponse
from mock import logger


@inventory_router.get("/{product_id}/stock", summary="Check product stock availability")
async def get_inventory(product_id: str, request: Request):
    await asyncio.sleep(random.uniform(0.05, 0.15))
    logger.info(f"GET /products/{product_id}/stock")
    result = mock_service.get_inventory(product_id)
    return AppResponse(response=result).model_dump(mode="json")
