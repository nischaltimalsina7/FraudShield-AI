from typing import Literal
from pydantic import BaseModel, Field


# Original transaction input
class TransactionInput(BaseModel):

    amount: float = Field(ge=0)
    merchant_category: str
    transaction_hour: int = Field(ge=0, le=23)
    card_type: str


# Input features for unsupervised models
class AnomalyInput(BaseModel):

    amount: float = Field(allow_inf_nan=False)
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)

    is_foreign: int = Field(ge=0, le=1)
    is_refund: int = Field(ge=0, le=1)
    card_expired: int = Field(ge=0, le=1)

    card_type: Literal[
        "Credit",
        "Debit",
        "Debit (Prepaid)"
    ]

    mcc: int = Field(ge=0, le=9999)

    use_chip: Literal[
        "Chip Transaction",
        "Online Transaction",
        "Swipe Transaction"
    ]


# Supported anomaly detection strategies
DetectionStrategy = Literal[
    "isolation_forest",
    "minibatch_kmeans",
    "combined_or",
    "combined_and"
]


# Input for combined anomaly detection
class EnsembleInput(AnomalyInput):

    strategy: DetectionStrategy = "isolation_forest"


# Additional features for supervised and hybrid models
class HybridInput(AnomalyInput):

    month: int = Field(ge=1, le=12)
    has_chip: int = Field(ge=0, le=1)

    current_age: float = Field(
        ge=0, allow_inf_nan=False
    )

    yearly_income: float = Field(
        allow_inf_nan=False
    )

    total_debt: float = Field(
        allow_inf_nan=False
    )

    credit_score: float = Field(
        allow_inf_nan=False
    )

    num_credit_cards: int = Field(ge=0)

    merchant_state: str = Field(min_length=1)
    card_brand: str = Field(min_length=1)

# A real 2019 test transaction, scored by Saul's models
class AdvancedInput(BaseModel):

    transaction_id: int = Field(ge=0)


# Hybrid fields plus the transaction id, so both systems
# can score the same transaction side by side
class CombinedInput(HybridInput):

    transaction_id: int = Field(ge=0)
