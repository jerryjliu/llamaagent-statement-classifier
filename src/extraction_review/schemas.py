"""
Extraction schemas for financial statement document types.
"""

from typing import Literal
from pydantic import BaseModel, Field


class Transaction(BaseModel):
    """A single financial transaction."""

    date: str | None = Field(default=None, description="Transaction date")
    description: str | None = Field(
        default=None, description="Transaction description or memo"
    )
    amount: float | None = Field(
        default=None, description="Transaction amount (negative for debits/charges)"
    )


class Fee(BaseModel):
    """A fee or charge on the account."""

    description: str | None = Field(default=None, description="Fee description")
    amount: float | None = Field(default=None, description="Fee amount")


class CheckingStatementSchema(BaseModel):
    """Schema for checking/bank account statements."""

    # Account metadata
    bank_name: str | None = Field(default=None, description="Name of the bank")
    account_number: str | None = Field(
        default=None, description="Account number (may be partially masked)"
    )
    account_holder_name: str | None = Field(
        default=None, description="Name of the account holder"
    )

    # Statement period
    statement_start_date: str | None = Field(
        default=None, description="Start date of the statement period"
    )
    statement_end_date: str | None = Field(
        default=None, description="End date of the statement period"
    )

    # Balances
    opening_balance: float | None = Field(
        default=None, description="Account balance at the start of the period"
    )
    closing_balance: float | None = Field(
        default=None, description="Account balance at the end of the period"
    )

    # Transactions and fees
    transactions: list[Transaction] | None = Field(
        default=None, description="List of transactions during the statement period"
    )
    fees: list[Fee] | None = Field(
        default=None, description="List of fees charged during the statement period"
    )


class CreditCardStatementSchema(BaseModel):
    """Schema for credit card statements."""

    # Issuer metadata
    issuer_name: str | None = Field(
        default=None, description="Name of the credit card issuer"
    )
    card_number: str | None = Field(
        default=None, description="Card number (typically last 4 digits)"
    )
    account_holder_name: str | None = Field(
        default=None, description="Name of the cardholder"
    )

    # Statement period
    statement_start_date: str | None = Field(
        default=None, description="Start date of the billing cycle"
    )
    statement_end_date: str | None = Field(
        default=None, description="End date of the billing cycle"
    )
    payment_due_date: str | None = Field(
        default=None, description="Payment due date"
    )

    # Summary of charges
    previous_balance: float | None = Field(
        default=None, description="Previous statement balance"
    )
    payments_credits: float | None = Field(
        default=None, description="Total payments and credits applied"
    )
    purchases: float | None = Field(
        default=None, description="Total new purchases"
    )
    fees_charged: float | None = Field(
        default=None, description="Total fees charged"
    )
    interest_charged: float | None = Field(
        default=None, description="Total interest charged"
    )
    new_balance: float | None = Field(
        default=None, description="New statement balance"
    )

    # Minimum payment details
    minimum_payment_due: float | None = Field(
        default=None, description="Minimum payment amount due"
    )

    # Transactions
    transactions: list[Transaction] | None = Field(
        default=None, description="Itemized list of transactions"
    )


class Holding(BaseModel):
    """A single investment holding/position."""

    symbol: str | None = Field(default=None, description="Ticker symbol or CUSIP")
    description: str | None = Field(
        default=None, description="Security name or description"
    )
    quantity: float | None = Field(default=None, description="Number of shares/units")
    price: float | None = Field(
        default=None, description="Price per share/unit"
    )
    market_value: float | None = Field(
        default=None, description="Total market value of the position"
    )


class BrokerageStatementSchema(BaseModel):
    """Schema for brokerage/investment account statements."""

    # Account metadata
    firm_name: str | None = Field(
        default=None, description="Name of the brokerage firm"
    )
    account_number: str | None = Field(
        default=None, description="Account number (may be partially masked)"
    )
    account_holder_name: str | None = Field(
        default=None, description="Name of the account holder"
    )

    # Statement period
    statement_start_date: str | None = Field(
        default=None, description="Start date of the statement period"
    )
    statement_end_date: str | None = Field(
        default=None, description="End date of the statement period"
    )

    # Account value
    beginning_account_value: float | None = Field(
        default=None, description="Total account value at the start of the period"
    )
    ending_account_value: float | None = Field(
        default=None, description="Total account value at the end of the period"
    )

    # Cash balance
    cash_balance: float | None = Field(
        default=None, description="Cash/money market balance in the account"
    )

    # Holdings
    holdings: list[Holding] | None = Field(
        default=None, description="List of investment positions/holdings"
    )

    # Transaction activity
    transactions: list[Transaction] | None = Field(
        default=None, description="List of transactions during the statement period"
    )

    # Fees
    fees: list[Fee] | None = Field(
        default=None, description="List of fees charged during the statement period"
    )


# Document type classification
DocumentType = Literal["checking_statement", "credit_card_statement", "brokerage_statement"]


class FinancialStatementData(BaseModel):
    """
    Unified presentation schema for all financial statement types.
    The workflow classifies the document and populates the appropriate nested schema.
    """

    document_type: DocumentType | None = Field(
        default=None, description="Type of financial statement"
    )
    checking_statement: CheckingStatementSchema | None = Field(
        default=None, description="Checking account statement data (if applicable)"
    )
    credit_card_statement: CreditCardStatementSchema | None = Field(
        default=None, description="Credit card statement data (if applicable)"
    )
    brokerage_statement: BrokerageStatementSchema | None = Field(
        default=None, description="Brokerage statement data (if applicable)"
    )
