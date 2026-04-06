import asyncio
import random

from fastapi import Request

from mock.api import kb_search_router
from mock.service.mock_service import mock_service
from mock.schemas.kb_search import KBSearchRequest
from mock.schemas.api_response import AppResponse
from mock import logger


@kb_search_router.post("/search", summary="Search knowledge base articles")
async def search_kb(request_body: KBSearchRequest, request: Request):
    await asyncio.sleep(random.uniform(0.05, 0.15))
    logger.info(f"POST /kb/search | query='{request_body.query}' top_k={request_body.top_k}")
    result = mock_service.search_kb(request_body)
    return AppResponse(response=result).model_dump(mode="json")
