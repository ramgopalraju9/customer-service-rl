""" Mock API response models — mirrors src/schemas/api_response.py, self-contained """

import json
from typing import Optional, TypeVar, List
from pydantic import BaseModel, Field

T = TypeVar("T")


class AppError(BaseModel):
    """ Individual error detail """
    code:    str = Field(description="Error code")
    message: T   = Field(description="Error message")


class AppFault(BaseModel):
    """ Error container with label identifying mock backend """
    label:     str = "RL-CAS-MOCK"
    field:     str = "RL-CAS-MOCK"
    validator: str = "Simple"
    errors: Optional[List[AppError]] = []


class AppResponse(BaseModel):
    """ Standard response envelope — success puts data in response, errors go in faults """
    response: Optional[T]              = None
    faults:   Optional[List[AppFault]] = None


def convert_to_json(obj) -> str:
    return json.dumps(obj.model_dump(mode="json"))
