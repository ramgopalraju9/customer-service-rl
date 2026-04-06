import asyncio
import random

from fastapi import Request

from mock.api import auth_router
from mock.service.mock_service import mock_service
from mock.schemas.auth import AuthResetRequest
from mock.schemas.api_response import AppResponse
from mock import logger


@auth_router.post("/reset", summary="Trigger password or 2FA reset")
async def reset_auth(request_body: AuthResetRequest, request: Request):
    await asyncio.sleep(random.uniform(0.05, 0.15))
    logger.info(f"POST /auth/reset | email={request_body.email} type={request_body.reset_type}")
    result = mock_service.reset_auth(request_body)
    return AppResponse(response=result).model_dump(mode="json")
