import asyncio
import random

from fastapi import Request

from mock.api import refunds_router
from mock.service.mock_service import mock_service
from mock.schemas.refunds import RefundRequest
from mock.schemas.api_response import AppResponse
from mock import logger


@refunds_router.post("/", summary="Create a refund")
async def create_refund(request_body: RefundRequest, request: Request):
    await asyncio.sleep(random.uniform(0.1, 0.4))
    logger.info(f"POST /refunds | order_id={request_body.order_id}")
    result = mock_service.create_refund(request_body)
    return AppResponse(response=result).model_dump(mode="json")
