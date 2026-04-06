from typing import List
from pydantic import BaseModel


class OrderItem(BaseModel):
    name: str
    qty:  int


class OrderResponse(BaseModel):
    order_id:      str
    status:        str            # delivered | in_transit | processing | delayed | cancelled
    customer_id:   str            # navigable → GET /rl-cas/customers/{customer_id}
    tracking_id:   str            # navigable → GET /rl-cas/shipments/{tracking_id}
    items:         List[OrderItem]
    total:         float
    delivery_date: str
    seller:        str
    success:       bool = True
