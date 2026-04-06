from typing import Optional
from pydantic import BaseModel


class InventoryResponse(BaseModel):
    product_id:   str
    name:         str
    in_stock:     bool
    quantity:     int
    restock_date: Optional[str] = None     # None when in_stock is True
    success:      bool = True
