import json
from typing import Optional, TypeVar, List
from pydantic import BaseModel, Field

T = TypeVar("T")

class AppError(BaseModel):
    """ used when to throw the error in the api response"""
    code: str = Field(description="Error code")
    message: T = Field(description="Error message")

class AppFault(BaseModel):
    """ used when faults to throw the error in the api response"""
    label: str = "RL-CAS"
    field: str = "RL-CAS"
    validator: str = "Simple"
    errors: Optional[List[AppError]] = []

class AppResponse(BaseModel):
    """ used when to send the api response"""
    response: Optional[T] = None
    faults: Optional[List[AppFault]] = None

def convert_to_json(obj):
    return json.dumps(obj.model_dump(mode="json"))