"""
Configuration for financial statement extraction workflow.
Defines schemas for checking, credit card, and brokerage statements.
"""

from __future__ import annotations

from typing import Literal

from llama_cloud import ExtractConfig
from llama_cloud.types import ClassifierRule
from llama_cloud_services.extract import ExtractMode
from pydantic import BaseModel, Field


EXTRACTED_DATA_COLLECTION: str = "financial-statements"

# Classification rules for document routing
CLASSIFICATION_RULES = [
    ClassifierRule(
        type="checking_statement",
        description="Bank checking or savings account statements showing account number, statement period, opening and closing balances, deposits, withdrawals, and transaction history.",
    ),
    ClassifierRule(
        type="credit_card_statement",
        description="Credit card billing statements showing card issuer, account summary, payment due dates, minimum payment, credit limit, and itemized charges or transactions.",
    ),
    ClassifierRule(
        type="brokerage_statement",
        description="Investment or brokerage account statements showing portfolio holdings, securities positions, market values, dividends, trades, and account performance.",
    ),
]


# --- Extraction Schemas (used by LlamaExtract) ---


class Transaction(BaseModel):
    date: str | None = Field(default=None, description="Transaction date")
    description: str | None = Field(default=None, description="Transaction description")
    amount: float | None = Field(default=None, description="Transaction amount")


class CheckingStatementSchema(BaseModel):
    """Schema for checking/savings account statements."""

    account_number: str | None = Field(
        default=None, description="Account number (may be partially masked)"
    )
    account_holder_name: str | None = Field(
        default=None, description="Name of the account holder"
    )
    bank_name: str | None = Field(default=None, description="Name of the bank")
    statement_period_start: str | None = Field(
        default=None, description="Start date of statement period"
    )
    statement_period_end: str | None = Field(
        default=None, description="End date of statement period"
    )
    opening_balance: float | None = Field(
        default=None, description="Opening/beginning balance"
    )
    closing_balance: float | None = Field(
        default=None, description="Closing/ending balance"
    )
    total_deposits: float | None = Field(
        default=None, description="Total deposits during period"
    )
    total_withdrawals: float | None = Field(
        default=None, description="Total withdrawals during period"
    )
    transactions: list[Transaction] | None = Field(
        default=None, description="List of transactions"
    )
    fees: float | None = Field(default=None, description="Total fees charged")


class CreditCardTransaction(BaseModel):
    date: str | None = Field(default=None, description="Transaction date")
    merchant: str | None = Field(default=None, description="Merchant name")
    category: str | None = Field(
        default=None, description="Transaction category if available"
    )
    amount: float | None = Field(default=None, description="Transaction amount")


class CreditCardStatementSchema(BaseModel):
    """Schema for credit card billing statements."""

    account_number: str | None = Field(
        default=None, description="Card number (typically last 4 digits)"
    )
    card_holder_name: str | None = Field(
        default=None, description="Name of the card holder"
    )
    card_holder_address: str | None = Field(
        default=None, description="Mailing address of the card holder"
    )
    issuer_name: str | None = Field(
        default=None, description="Credit card issuer/bank name"
    )
    statement_date: str | None = Field(
        default=None, description="Statement closing date"
    )
    payment_due_date: str | None = Field(
        default=None, description="Payment due date"
    )
    previous_balance: float | None = Field(
        default=None, description="Previous statement balance"
    )
    payments_received: float | None = Field(
        default=None, description="Total payments received"
    )
    new_charges: float | None = Field(
        default=None, description="Total new charges this period"
    )
    current_balance: float | None = Field(
        default=None, description="Current balance due"
    )
    minimum_payment: float | None = Field(
        default=None, description="Minimum payment required"
    )
    credit_limit: float | None = Field(default=None, description="Credit limit")
    available_credit: float | None = Field(
        default=None, description="Available credit"
    )
    apr: float | None = Field(default=None, description="Annual percentage rate")
    transactions: list[CreditCardTransaction] | None = Field(
        default=None, description="Itemized transactions"
    )


class Holding(BaseModel):
    symbol: str | None = Field(default=None, description="Stock/fund ticker symbol")
    name: str | None = Field(default=None, description="Security name")
    quantity: float | None = Field(default=None, description="Number of shares/units")
    price: float | None = Field(default=None, description="Price per share")
    market_value: float | None = Field(default=None, description="Total market value")
    cost_basis: float | None = Field(
        default=None, description="Cost basis if available"
    )


class BrokerageTransaction(BaseModel):
    date: str | None = Field(default=None, description="Transaction date")
    transaction_type: str | None = Field(
        default=None, description="Type: buy, sell, dividend, etc."
    )
    symbol: str | None = Field(default=None, description="Security symbol")
    quantity: float | None = Field(default=None, description="Number of shares")
    price: float | None = Field(default=None, description="Price per share")
    amount: float | None = Field(default=None, description="Total transaction amount")


class BrokerageStatementSchema(BaseModel):
    """Schema for brokerage/investment account statements."""

    account_number: str | None = Field(
        default=None, description="Account number"
    )
    account_holder_name: str | None = Field(
        default=None, description="Account holder name"
    )
    broker_name: str | None = Field(default=None, description="Brokerage firm name")
    statement_period_start: str | None = Field(
        default=None, description="Statement period start date"
    )
    statement_period_end: str | None = Field(
        default=None, description="Statement period end date"
    )
    total_account_value: float | None = Field(
        default=None, description="Total account value"
    )
    cash_balance: float | None = Field(
        default=None, description="Cash/money market balance"
    )
    securities_value: float | None = Field(
        default=None, description="Total securities value"
    )
    holdings: list[Holding] | None = Field(
        default=None, description="Portfolio holdings"
    )
    transactions: list[BrokerageTransaction] | None = Field(
        default=None, description="Transaction activity"
    )
    fees: float | None = Field(default=None, description="Total fees charged")
    dividends_received: float | None = Field(
        default=None, description="Total dividends received"
    )


# --- Presentation Schema (unified for UI) ---

StatementType = Literal["checking_statement", "credit_card_statement", "brokerage_statement"]


class FinancialStatementSchema(BaseModel):
    """Unified presentation schema combining all statement types for UI display."""

    statement_type: StatementType = Field(description="Type of financial statement")

    # Checking statement fields
    checking: CheckingStatementSchema | None = Field(
        default=None, description="Checking statement data (if applicable)"
    )

    # Credit card statement fields
    credit_card: CreditCardStatementSchema | None = Field(
        default=None, description="Credit card statement data (if applicable)"
    )

    # Brokerage statement fields
    brokerage: BrokerageStatementSchema | None = Field(
        default=None, description="Brokerage statement data (if applicable)"
    )


# Mapping from classification type to extraction schema
SCHEMA_MAP: dict[str, type[BaseModel]] = {
    "checking_statement": CheckingStatementSchema,
    "credit_card_statement": CreditCardStatementSchema,
    "brokerage_statement": BrokerageStatementSchema,
}


EXTRACT_CONFIG = ExtractConfig(
    extraction_mode=ExtractMode.PREMIUM,
    system_prompt=None,
    use_reasoning=False,
    cite_sources=True,
    confidence_scores=True,
)
