"""
Configuration for the financial statement extraction workflow.
"""

from __future__ import annotations

from llama_cloud import ExtractConfig
from llama_cloud.types import ClassifierRule
from llama_cloud_services.extract import ExtractMode

from .schemas import (
    FinancialStatementData,
    CheckingStatementSchema,
    CreditCardStatementSchema,
    BrokerageStatementSchema,
)

# The name of the collection to use for storing extracted data
EXTRACTED_DATA_COLLECTION: str = "financial-statements"


# Presentation schema for the review UI
ExtractionSchema = FinancialStatementData


# Classification rules for routing documents to appropriate extraction schemas
CLASSIFICATION_RULES = [
    ClassifierRule(
        type="checking_statement",
        description=(
            "Bank checking or savings account statements that show account number, "
            "statement period dates, opening and closing balances, deposits, "
            "withdrawals, and transaction history. May include fees such as "
            "overdraft fees or monthly service charges."
        ),
    ),
    ClassifierRule(
        type="credit_card_statement",
        description=(
            "Credit card billing statements showing card number (usually last 4 digits), "
            "previous balance, payments, new charges, interest, fees, minimum payment due, "
            "payment due date, and itemized transaction list. Issued by credit card "
            "companies or banks."
        ),
    ),
    ClassifierRule(
        type="brokerage_statement",
        description=(
            "Investment or brokerage account statements showing securities holdings, "
            "stock/bond/fund positions with quantities and market values, account value, "
            "cash balance, dividends, buy/sell transactions, and fees. "
            "Issued by brokerage firms or investment companies."
        ),
    ),
]


# Map classification types to extraction schemas
EXTRACTION_SCHEMA_MAP: dict[str, type] = {
    "checking_statement": CheckingStatementSchema,
    "credit_card_statement": CreditCardStatementSchema,
    "brokerage_statement": BrokerageStatementSchema,
}


EXTRACT_CONFIG = ExtractConfig(
    extraction_mode=ExtractMode.PREMIUM,
    system_prompt=None,
    citation_bbox=True,
    use_reasoning=False,
    cite_sources=True,
    confidence_scores=True,
)
