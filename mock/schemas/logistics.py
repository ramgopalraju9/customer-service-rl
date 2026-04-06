from pydantic import BaseModel


class ShipmentResponse(BaseModel):
    tracking_id:        str
    status:             str     # delivered | in_transit | out_for_delivery | delayed | returned_to_sender
    carrier:            str
    current_location:   str
    estimated_delivery: str
    success:            bool = True
