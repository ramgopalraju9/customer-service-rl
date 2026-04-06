from typing import Optional
from pydantic import BaseModel


class RefundRequest(BaseModel):
    order_id: str
    reason:   str
    amount:   Optional[float] = None    # if None → automatically set to order.total


class RefundResponse(BaseModel):
    refund_id: str     # format: REF-{order_id[:6].upper()} — traceable back to order
    order_id:  str     # back-link to source order
    status:    str     # approved | pending | rejected
    eta_days:  int
    amount:    float   # always equals order.total when amount not explicitly provided
    success:   bool = True
