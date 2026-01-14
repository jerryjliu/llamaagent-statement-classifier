"""
Configuration for financial statement extraction and classification.
"""

from __future__ import annotations

from typing import Literal

from llama_cloud import ExtractConfig
from llama_cloud.types import ClassifierRule
from llama_cloud_services.extract import ExtractMode
from pydantic import BaseModel, Field


EXTRACTED_DATA_COLLECTION: str = "financial-statements"

# Document type identifiers
CHECKING_STATEMENT = "checking_statement"
CREDIT_CARD_STATEMENT = "credit_card_statement"

StatementType = Literal["checking_statement", "credit_card_statement"]


# Classification rules for document routing
CLASSIFICATION_RULES = [
    ClassifierRule(
        type=CHECKING_STATEMENT,
        description=(
            "Bank checking account statements showing account number, routing number, "
            "statement period dates, opening and closing balances, deposits, withdrawals, "
            "check transactions, and monthly fees. Usually from retail banks."
        ),
    ),
    ClassifierRule(
        type=CREDIT_CARD_STATEMENT,
        description=(
            "Credit card billing statements showing card issuer, account number, "
            "statement closing date, payment due date, previous balance, new charges, "
            "payments received, minimum payment due, credit limit, and itemized transactions "
            "with merchant names and purchase amounts."
        ),
    ),
]


# --- Extraction Schemas ---

class Transaction(BaseModel):
    """Individual transaction record."""
    date: str | None = Field(default=None, description="Transaction date")
    description: str | None = Field(default=None, description="Transaction description or merchant name")
    amount: float | None = Field(default=None, description="Transaction amount (positive for credits, negative for debits)")
    category: str | None = Field(default=None, description="Transaction category if available")


class CheckingStatementSchema(BaseModel):
    """Schema for checking account statements."""
    bank_name: str | None = Field(default=None, description="Name of the bank")
    account_number: str | None = Field(default=None, description="Account number (may be partially masked)")
    routing_number: str | None = Field(default=None, description="Bank routing number")
    statement_period_start: str | None = Field(default=None, description="Start date of statement period")
    statement_period_end: str | None = Field(default=None, description="End date of statement period")
    opening_balance: float | None = Field(default=None, description="Balance at start of period")
    closing_balance: float | None = Field(default=None, description="Balance at end of period")
    total_deposits: float | None = Field(default=None, description="Total deposits during period")
    total_withdrawals: float | None = Field(default=None, description="Total withdrawals during period")
    transactions: list[Transaction] | None = Field(default=None, description="List of transactions")
    fees: list[Transaction] | None = Field(default=None, description="List of fees charged")


class PaymentDetails(BaseModel):
    """Credit card payment information."""
    minimum_payment: float | None = Field(default=None, description="Minimum payment due")
    payment_due_date: str | None = Field(default=None, description="Date payment is due")
    previous_balance: float | None = Field(default=None, description="Previous statement balance")
    payments_received: float | None = Field(default=None, description="Total payments received")
    new_charges: float | None = Field(default=None, description="Total new charges")
    current_balance: float | None = Field(default=None, description="Current balance due")


class CreditCardStatementSchema(BaseModel):
    """Schema for credit card statements."""
    issuer_name: str | None = Field(default=None, description="Credit card issuer name")
    card_type: str | None = Field(default=None, description="Type of card (Visa, Mastercard, etc.)")
    account_number: str | None = Field(default=None, description="Account number (usually last 4 digits)")
    statement_date: str | None = Field(default=None, description="Statement closing date")
    credit_limit: float | None = Field(default=None, description="Credit limit")
    available_credit: float | None = Field(default=None, description="Available credit")
    payment_details: PaymentDetails | None = Field(default=None, description="Payment summary information")
    transactions: list[Transaction] | None = Field(default=None, description="Itemized transactions")
    interest_charged: float | None = Field(default=None, description="Interest charges for the period")
    annual_fee: float | None = Field(default=None, description="Annual fee if applicable")


# --- Unified Presentation Schema ---

class FinancialStatementData(BaseModel):
    """
    Unified presentation schema for all financial statement types.
    Only one of the statement-specific fields will be populated based on document type.
    """
    statement_type: StatementType | None = Field(
        default=None,
        description="Type of financial statement"
    )
    checking_statement: CheckingStatementSchema | None = Field(
        default=None,
        description="Checking account statement data"
    )
    credit_card_statement: CreditCardStatementSchema | None = Field(
        default=None,
        description="Credit card statement data"
    )


# Mapping from statement type to extraction schema
EXTRACTION_SCHEMAS: dict[StatementType, type[BaseModel]] = {
    CHECKING_STATEMENT: CheckingStatementSchema,
    CREDIT_CARD_STATEMENT: CreditCardStatementSchema,
}


EXTRACT_CONFIG = ExtractConfig(
    extraction_mode=ExtractMode.PREMIUM,
    system_prompt="Extract all financial data accurately. Pay attention to dates, amounts, and account numbers.",
    use_reasoning=False,
    cite_sources=True,
    confidence_scores=True,
)
