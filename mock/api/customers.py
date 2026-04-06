import asyncio
import random

from fastapi import Request

from mock.api import customers_router
from mock.service.mock_service import mock_service
from mock.schemas.api_response import AppResponse
from mock import logger


@customers_router.get("/{customer_id}", summary="Get customer CRM profile")
async def get_customer(customer_id: str, request: Request):
    await asyncio.sleep(random.uniform(0.05, 0.2))
    logger.info(f"GET /customers/{customer_id}")
    result = mock_service.get_customer(customer_id)
    return AppResponse(response=result).model_dump(mode="json")
