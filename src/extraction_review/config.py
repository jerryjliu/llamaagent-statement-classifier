"""
Configuration for financial statement extraction.

Supports classification and extraction of:
- Checking account statements
- Credit card statements
- Brokerage statements
"""

from __future__ import annotations

from typing import Literal

from llama_cloud import ExtractConfig
from llama_cloud.types import ClassifierRule
from llama_cloud_services.extract import ExtractMode
from pydantic import BaseModel, Field


EXTRACTED_DATA_COLLECTION: str = "financial-statements"


# --- Checking Account Statement Schema ---


class CheckingTransaction(BaseModel):
    """Individual transaction on a checking account."""

    date: str | None = Field(default=None, description="Transaction date")
    description: str | None = Field(default=None, description="Transaction description")
    amount: float | None = Field(default=None, description="Transaction amount (negative for debits)")
    balance: float | None = Field(default=None, description="Running balance after transaction")


class CheckingStatementSchema(BaseModel):
    """Schema for checking account statements."""

    account_holder_name: str | None = Field(default=None, description="Name of the account holder")
    account_number: str | None = Field(default=None, description="Bank account number (may be partially masked)")
    bank_name: str | None = Field(default=None, description="Name of the bank or financial institution")
    statement_period_start: str | None = Field(default=None, description="Start date of statement period")
    statement_period_end: str | None = Field(default=None, description="End date of statement period")
    opening_balance: float | None = Field(default=None, description="Account balance at start of period")
    closing_balance: float | None = Field(default=None, description="Account balance at end of period")
    total_deposits: float | None = Field(default=None, description="Sum of all deposits during period")
    total_withdrawals: float | None = Field(default=None, description="Sum of all withdrawals during period")
    transactions: list[CheckingTransaction] | None = Field(default=None, description="List of transactions")
    fees: float | None = Field(default=None, description="Total fees charged during period")
    interest_earned: float | None = Field(default=None, description="Interest earned during period")


# --- Credit Card Statement Schema ---


class CreditCardTransaction(BaseModel):
    """Individual transaction on a credit card."""

    date: str | None = Field(default=None, description="Transaction date")
    merchant: str | None = Field(default=None, description="Merchant or payee name")
    category: str | None = Field(default=None, description="Transaction category if available")
    amount: float | None = Field(default=None, description="Transaction amount")


class CreditCardStatementSchema(BaseModel):
    """Schema for credit card statements."""

    cardholder_name: str | None = Field(default=None, description="Name of the cardholder")
    card_number: str | None = Field(default=None, description="Credit card number (usually masked)")
    issuer_name: str | None = Field(default=None, description="Credit card issuer name")
    statement_date: str | None = Field(default=None, description="Statement closing date")
    payment_due_date: str | None = Field(default=None, description="Payment due date")
    previous_balance: float | None = Field(default=None, description="Balance from previous statement")
    payments_received: float | None = Field(default=None, description="Total payments received")
    new_charges: float | None = Field(default=None, description="Total new charges")
    credits: float | None = Field(default=None, description="Total credits or refunds")
    interest_charged: float | None = Field(default=None, description="Interest charges")
    fees_charged: float | None = Field(default=None, description="Total fees charged")
    current_balance: float | None = Field(default=None, description="Current statement balance")
    minimum_payment: float | None = Field(default=None, description="Minimum payment due")
    credit_limit: float | None = Field(default=None, description="Credit limit on the account")
    available_credit: float | None = Field(default=None, description="Available credit remaining")
    transactions: list[CreditCardTransaction] | None = Field(default=None, description="Itemized transactions")


# --- Brokerage Statement Schema ---


class Holding(BaseModel):
    """Individual security holding."""

    symbol: str | None = Field(default=None, description="Ticker symbol")
    security_name: str | None = Field(default=None, description="Full name of security")
    quantity: float | None = Field(default=None, description="Number of shares or units held")
    price: float | None = Field(default=None, description="Current price per share")
    market_value: float | None = Field(default=None, description="Total market value of holding")
    cost_basis: float | None = Field(default=None, description="Original cost basis")
    gain_loss: float | None = Field(default=None, description="Unrealized gain or loss")


class BrokerageTransaction(BaseModel):
    """Individual brokerage transaction."""

    date: str | None = Field(default=None, description="Transaction date")
    type: str | None = Field(default=None, description="Transaction type (buy, sell, dividend, etc.)")
    symbol: str | None = Field(default=None, description="Security ticker symbol")
    description: str | None = Field(default=None, description="Transaction description")
    quantity: float | None = Field(default=None, description="Number of shares")
    price: float | None = Field(default=None, description="Price per share")
    amount: float | None = Field(default=None, description="Total transaction amount")


class BrokerageStatementSchema(BaseModel):
    """Schema for brokerage account statements."""

    account_holder_name: str | None = Field(default=None, description="Name of the account holder")
    account_number: str | None = Field(default=None, description="Brokerage account number")
    broker_name: str | None = Field(default=None, description="Name of the brokerage firm")
    statement_period_start: str | None = Field(default=None, description="Start date of statement period")
    statement_period_end: str | None = Field(default=None, description="End date of statement period")
    total_account_value: float | None = Field(default=None, description="Total value of the account")
    cash_balance: float | None = Field(default=None, description="Cash balance in the account")
    securities_value: float | None = Field(default=None, description="Total value of securities")
    holdings: list[Holding] | None = Field(default=None, description="List of security holdings")
    transactions: list[BrokerageTransaction] | None = Field(default=None, description="Transaction activity")
    dividends_received: float | None = Field(default=None, description="Dividends received during period")
    fees: float | None = Field(default=None, description="Fees charged during period")


# --- Combined Presentation Schema ---


StatementType = Literal["checking", "credit_card", "brokerage", "unknown"]


class FinancialStatementData(BaseModel):
    """Combined schema for all financial statement types, used for review and display."""

    statement_type: StatementType = Field(description="Type of financial statement")
    checking: CheckingStatementSchema | None = Field(default=None, description="Checking statement data if applicable")
    credit_card: CreditCardStatementSchema | None = Field(default=None, description="Credit card statement data if applicable")
    brokerage: BrokerageStatementSchema | None = Field(default=None, description="Brokerage statement data if applicable")


# --- Classification Rules ---


CLASSIFICATION_RULES: list[ClassifierRule] = [
    ClassifierRule(
        type="checking",
        description="Bank checking or savings account statements showing deposits, withdrawals, debits, credits, running balance, and typically include an opening and closing balance for the statement period.",
    ),
    ClassifierRule(
        type="credit_card",
        description="Credit card statements showing charges, payments, credits, interest, minimum payment due, payment due date, and credit limit information.",
    ),
    ClassifierRule(
        type="brokerage",
        description="Investment or brokerage account statements showing portfolio holdings, securities positions, market values, buy/sell transactions, dividends, and account performance.",
    ),
]


# --- Extraction Configuration ---


EXTRACT_CONFIG = ExtractConfig(
    extraction_mode=ExtractMode.PREMIUM,
    system_prompt=None,
    citation_bbox=True,
    use_reasoning=False,
    cite_sources=True,
    confidence_scores=True,
)
