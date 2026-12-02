
from typing import Literal
from pydantic import BaseModel, Field
# Import tools for defining and validating data
from pydantic import BaseModel, Field
from pydantic import BaseModel, Field


# Define the required transaction information
class TransactionInput(BaseModel):
    amount: float = Field(ge=0)
    merchant_category: str
    transaction_hour: int = Field(ge=0, le=23)
    card_type: str

# Define payment card anomaly detection inputs
class AnomalyInput(BaseModel):
    amount: float = Field(allow_inf_nan=False)
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)

    is_foreign: int = Field(ge=0, le=1)
    is_refund: int = Field(ge=0, le=1)
    card_expired: int = Field(ge=0, le=1)

    card_type: Literal["Credit", "Debit", "Debit (Prepaid)"]

    mcc: int = Field(ge=0, le=9999)

    use_chip: Literal[
        "Chip Transaction",
        "Online Transaction",
        "Swipe Transaction"
    ]