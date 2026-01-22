"""
Tests for financial statement extraction workflow.
"""

import pytest
import warnings

from extraction_review.clients import fake
from extraction_review.config import FinancialStatementData, EXTRACTED_DATA_COLLECTION
from extraction_review.process_file import workflow as process_file_workflow
from extraction_review.process_file import FileEvent
from workflows.events import StartEvent
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.metadata_workflow import MetadataResponse


@pytest.mark.asyncio
async def test_process_file_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
    if fake is None:
        warnings.warn(
            "Skipping test because it cannot be mocked. Set `FAKE_LLAMA_CLOUD=true` in your environment to enable this test..."
        )
        return

    file_id = fake.files.preload(path="tests/files/test.pdf")

    # Stub extraction to return valid structured data matching the checking schema
    fake.extract.stub_run(
        matcher=None,
        data={
            "account_holder_name": "John Doe",
            "account_number": "****1234",
            "bank_name": "Test Bank",
            "statement_period_start": "2024-01-01",
            "statement_period_end": "2024-01-31",
            "opening_balance": 1000.00,
            "closing_balance": 1500.00,
            "total_deposits": 600.00,
            "total_withdrawals": 100.00,
            "transactions": [
                {
                    "date": "2024-01-15",
                    "description": "Direct Deposit",
                    "amount": 500.00,
                    "balance": 1500.00,
                }
            ],
            "fees": 0.00,
            "interest_earned": 0.50,
        },
        once=False,
    )

    result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))
    assert result is not None
    assert isinstance(result, str)
    assert len(result) == 7


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    result = await metadata_workflow.run(start_event=StartEvent())
    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION
    schema = result.json_schema
    assert "statement_type" in schema.get("properties", {})
    assert "checking" in schema.get("properties", {})
    assert "credit_card" in schema.get("properties", {})
    assert "brokerage" in schema.get("properties", {})
