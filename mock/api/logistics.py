import asyncio
import random

from fastapi import Request

from mock.api import logistics_router
from mock.service.mock_service import mock_service
from mock.schemas.api_response import AppResponse
from mock import logger


@logistics_router.get("/{tracking_id}", summary="Get shipment tracking details")
async def get_shipment(tracking_id: str, request: Request):
    await asyncio.sleep(random.uniform(0.05, 0.2))
    logger.info(f"GET /shipments/{tracking_id}")
    result = mock_service.get_shipment(tracking_id)
    return AppResponse(response=result).model_dump(mode="json")
