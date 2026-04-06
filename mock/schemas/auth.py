from pydantic import BaseModel


class AuthResetRequest(BaseModel):
    email:      str
    reset_type: str = "password"    # password | 2fa


class AuthResetResponse(BaseModel):
    reset_token:        str
    email:              str
    expires_in_minutes: int
    reset_type:         str
    success:            bool = True
