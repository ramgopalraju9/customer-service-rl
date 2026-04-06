""" Mock enterprise backend server — mirrors root server.py structure """

import uuid
import contextvars
import uvicorn

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

# Force-import each route module so @router decorators register on the router objects
import mock.api.orders
import mock.api.refunds
import mock.api.customers
import mock.api.auth
import mock.api.logistics
import mock.api.inventory
import mock.api.kb_search

from mock.api import (
    orders_router,
    refunds_router,
    customers_router,
    auth_router,
    logistics_router,
    inventory_router,
    kb_search_router,
)
from mock.schemas.api_response import AppResponse, AppFault, AppError
from mock.expection.exception_handling import MockUncheckedException
from mock.core.constants import title, version, docs_url, redocs_url, open_api_url, port, mock_prefix
from mock import logger

# Request-scoped identifier (same pattern as root server.py)
request_id = contextvars.ContextVar("unique_identifier", default='')


def application():
    app = FastAPI(
        title=title,
        version=version,
        docs_url=docs_url,
        redoc_url=redocs_url,
        openapi_url=open_api_url,
    )
    return app


app = application()

# CORS — open for local dev and agent calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register routers ──────────────────────────────────────────────────────────
app.include_router(orders_router,    prefix=mock_prefix + "/orders",    tags=["Orders"])
app.include_router(refunds_router,   prefix=mock_prefix + "/refunds",   tags=["Refunds"])
app.include_router(customers_router, prefix=mock_prefix + "/customers", tags=["CRM"])
app.include_router(auth_router,      prefix=mock_prefix + "/auth",      tags=["Auth"])
app.include_router(logistics_router, prefix=mock_prefix + "/shipments", tags=["Logistics"])
app.include_router(inventory_router, prefix=mock_prefix + "/products",  tags=["Inventory"])
app.include_router(kb_search_router, prefix=mock_prefix + "/kb",        tags=["KnowledgeBase"])


# ── Health check ──────────────────────────────────────────────────────────────
@app.get(mock_prefix + "/health", tags=["Health"], summary="Mock server health check")
def health():
    return AppResponse(
        response={
            "status":    "ok",
            "service":   "rl-cas-mock-api",
            "endpoints": 7,
            "docs":      docs_url,
        }
    ).model_dump(mode="json")


# ── Exception handlers (mirrors root server.py) ───────────────────────────────
@app.exception_handler(ValidationError)
def validation_exception_handler(request: Request, exc: ValidationError) -> JSONResponse:
    fault = AppFault(errors=[])
    for err in exc.errors():
        fault.errors.append(
            AppError(
                code=err["type"],
                message=f"{err['msg']} - {'/'.join(map(str, err['loc']))}",
            )
        )
    return JSONResponse(content=AppResponse(faults=[fault]).model_dump(mode="json"))


@app.exception_handler(MockUncheckedException)
def mock_exception_handler(request: Request, exc: MockUncheckedException) -> JSONResponse:
    fault = AppFault(errors=[AppError(code=exc.code, message=exc.message)])
    return JSONResponse(
        status_code=exc.status_code,
        content=AppResponse(faults=[fault]).model_dump(mode="json"),
    )


# ── Request ID middleware (same pattern as root server.py) ────────────────────
@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    uid = str(uuid.uuid4())[-16:].replace("-", "x")
    request_id.set(uid)
    logger.set_identifier(uid)
    request.state.identifier = uid
    return await call_next(request)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("mock.server:app", port=port, host="0.0.0.0")
