""" Main file where you start your server"""

import uuid
import contextvars
import uvicorn

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette import status

from src.schemas.api_response import AppFault, AppError, AppResponse
from src import logger
from src.expection.exception_handling import UncheckedException
from src.api import rl_cas, training_router, evaluation_router, demo_router
from src.core.constants import (api_prefix, docs_url, version, open_api_url,
                                title, port, redocs_url)

# Identification variable
request_id = contextvars.ContextVar("unique_identifier", default='')

# Fast api application creation with various cross-origins
def application():
    """
    This function will create the FastAPI application.
    """

    app = FastAPI(
        title=title,
        version=version,
        docs_url=docs_url,
        redoc_url= redocs_url,
        openapi_url=open_api_url
    )
    return app


application = application()
application.include_router(rl_cas, prefix=api_prefix, tags=["RL CAS APIs"])
application.include_router(training_router, prefix=api_prefix + "/training", tags=["Training"])
application.include_router(evaluation_router, prefix=api_prefix + "/evaluation", tags=["Evaluation"])
application.include_router(demo_router, prefix=api_prefix + "/demo", tags=["Demo"])

@application.exception_handler(ValidationError)
def validation_exception_handler(request: Request, exc: ValidationError) -> JSONResponse:
    faults = list()
    fault = AppFault(errors=list())
    for err in exc.errors():
        fault.errors.append(AppError(code=err['type'], message=f"{err['msg']} - {'/'.join(map(str, err['loc']))}"))
    faults.append(fault)
    return JSONResponse(content=(AppResponse(faults=faults).model_dump(mode="json")))


# middleware to include the unique id
@application.middleware("http")
async def custom_request_handler(request: Request, call_next):
    unique_identifier = str(uuid.uuid4())[-16:].replace("-","x")
    request_id.set(unique_identifier)
    identifier = request_id.get('unique_identifier')
    logger.set_identifier(identifier)
    request.state.identifier = identifier
    return await call_next(request)


# start the server
def main():
    """Entry point for `rl-cas-server` console script."""
    uvicorn.run("server:application", port=port, host='0.0.0.0')


if __name__ == '__main__':
    main()
