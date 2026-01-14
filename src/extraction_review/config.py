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
BROKERAGE_STATEMENT = "brokerage_statement"

StatementType = Literal["checking_statement", "credit_card_statement", "brokerage_statement"]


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
    ClassifierRule(
        type=BROKERAGE_STATEMENT,
        description=(
            "Investment brokerage account statements showing account value, cash balance, "
            "portfolio holdings with stock symbols and share quantities, market values, "
            "buy/sell transaction activity, dividends, and account fees. From investment firms."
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


class Holding(BaseModel):
    """Investment holding record."""
    symbol: str | None = Field(default=None, description="Stock/fund symbol or CUSIP")
    name: str | None = Field(default=None, description="Security name")
    quantity: float | None = Field(default=None, description="Number of shares/units")
    price: float | None = Field(default=None, description="Price per share")
    market_value: float | None = Field(default=None, description="Total market value")
    cost_basis: float | None = Field(default=None, description="Cost basis if available")
    gain_loss: float | None = Field(default=None, description="Unrealized gain/loss")


class InvestmentTransaction(BaseModel):
    """Investment transaction record."""
    date: str | None = Field(default=None, description="Transaction date")
    type: str | None = Field(default=None, description="Transaction type (buy, sell, dividend, etc.)")
    symbol: str | None = Field(default=None, description="Security symbol")
    quantity: float | None = Field(default=None, description="Number of shares")
    price: float | None = Field(default=None, description="Price per share")
    amount: float | None = Field(default=None, description="Total transaction amount")


class BrokerageStatementSchema(BaseModel):
    """Schema for brokerage account statements."""
    firm_name: str | None = Field(default=None, description="Brokerage firm name")
    account_number: str | None = Field(default=None, description="Account number")
    account_type: str | None = Field(default=None, description="Account type (individual, IRA, etc.)")
    statement_period_start: str | None = Field(default=None, description="Start date of statement period")
    statement_period_end: str | None = Field(default=None, description="End date of statement period")
    total_account_value: float | None = Field(default=None, description="Total account value")
    cash_balance: float | None = Field(default=None, description="Cash/money market balance")
    securities_value: float | None = Field(default=None, description="Total value of securities")
    holdings: list[Holding] | None = Field(default=None, description="Portfolio holdings")
    transactions: list[InvestmentTransaction] | None = Field(default=None, description="Transaction activity")
    dividends_received: float | None = Field(default=None, description="Total dividends for period")
    fees: list[Transaction] | None = Field(default=None, description="Account fees")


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
    brokerage_statement: BrokerageStatementSchema | None = Field(
        default=None,
        description="Brokerage account statement data"
    )


# Mapping from statement type to extraction schema
EXTRACTION_SCHEMAS: dict[StatementType, type[BaseModel]] = {
    CHECKING_STATEMENT: CheckingStatementSchema,
    CREDIT_CARD_STATEMENT: CreditCardStatementSchema,
    BROKERAGE_STATEMENT: BrokerageStatementSchema,
}


EXTRACT_CONFIG = ExtractConfig(
    extraction_mode=ExtractMode.PREMIUM,
    system_prompt="Extract all financial data accurately. Pay attention to dates, amounts, and account numbers.",
    use_reasoning=False,
    cite_sources=True,
    confidence_scores=True,
)
