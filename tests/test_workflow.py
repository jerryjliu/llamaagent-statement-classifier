import uuid

import pytest
from workflows.events import StartEvent

from extraction_review.clients import fake
from extraction_review.config import (
    EXTRACTED_DATA_COLLECTION,
    BrokerageStatementSchema,
    CheckingStatementSchema,
    CreditCardStatementSchema,
    FinancialStatementSchema,
)
from extraction_review.metadata_workflow import MetadataResponse
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import FileEvent
from extraction_review.process_file import workflow as process_file_workflow
from extraction_review.testing_utils import RequestMatcher, SchemaMatcher


@pytest.mark.asyncio
async def test_process_file_workflow() -> None:
    """Test that the workflow processes a financial statement end-to-end."""
    assert fake is not None, "Fake server should be enabled for tests"

    # Stub extraction to return valid data matching the schema
    fake.extract.stub_run(
        RequestMatcher(schema=SchemaMatcher(model=CheckingStatementSchema)),
        data={
            "account_number": "****1234",
            "bank_name": "Test Bank",
            "opening_balance": 1000.00,
            "closing_balance": 1500.00,
            "transactions": [],
        },
    )
    fake.extract.stub_run(
        RequestMatcher(schema=SchemaMatcher(model=CreditCardStatementSchema)),
        data={
            "account_number": "****5678",
            "issuer_name": "Test Card",
            "current_balance": 500.00,
            "minimum_payment": 25.00,
            "transactions": [],
        },
    )
    fake.extract.stub_run(
        RequestMatcher(schema=SchemaMatcher(model=BrokerageStatementSchema)),
        data={
            "account_number": "****9012",
            "broker_name": "Test Brokerage",
            "total_account_value": 50000.00,
            "cash_balance": 5000.00,
            "holdings": [],
            "transactions": [],
        },
    )

    file_id = str(uuid.uuid4())
    result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))

    assert result is not None
    assert isinstance(result, str)
    assert len(result) == 7


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    """Test that metadata workflow returns the correct schema and collection."""
    result = await metadata_workflow.run(start_event=StartEvent())

    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION

    # Verify the schema contains all statement type fields
    schema = result.json_schema
    assert "properties" in schema
    assert "statement_type" in schema["properties"]
    assert "checking" in schema["properties"]
    assert "credit_card" in schema["properties"]
    assert "brokerage" in schema["properties"]


@pytest.mark.asyncio
async def test_financial_statement_schema_structure() -> None:
    """Test that the unified schema correctly structures different statement types."""
    # Test checking statement
    checking = FinancialStatementSchema(
        statement_type="checking_statement",
        checking=CheckingStatementSchema(
            bank_name="Test Bank",
            opening_balance=1000.00,
            closing_balance=1500.00,
        ),
    )
    assert checking.statement_type == "checking_statement"
    assert checking.checking is not None
    assert checking.checking.bank_name == "Test Bank"

    # Test credit card statement
    credit_card = FinancialStatementSchema(
        statement_type="credit_card_statement",
        credit_card=CreditCardStatementSchema(
            issuer_name="Test Card Co",
            current_balance=500.00,
            minimum_payment=25.00,
        ),
    )
    assert credit_card.statement_type == "credit_card_statement"
    assert credit_card.credit_card is not None
    assert credit_card.credit_card.issuer_name == "Test Card Co"

    # Test brokerage statement
    brokerage = FinancialStatementSchema(
        statement_type="brokerage_statement",
        brokerage=BrokerageStatementSchema(
            broker_name="Test Brokerage",
            total_account_value=50000.00,
            cash_balance=5000.00,
        ),
    )
    assert brokerage.statement_type == "brokerage_statement"
    assert brokerage.brokerage is not None
    assert brokerage.brokerage.broker_name == "Test Brokerage"
