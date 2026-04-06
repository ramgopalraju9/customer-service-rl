from pydantic import BaseModel


class CustomerResponse(BaseModel):
    customer_id:    str
    name:           str
    tier:           str     # bronze | silver | gold | vip
    open_tickets:   int
    lifetime_value: float
    success:        bool = True
