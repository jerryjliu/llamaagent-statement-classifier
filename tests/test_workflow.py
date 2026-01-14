import warnings

import jsonref
import pytest

from extraction_review.clients import fake
from extraction_review.config import FinancialStatementData, EXTRACTED_DATA_COLLECTION
from extraction_review.metadata_workflow import MetadataResponse
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import FileEvent
from extraction_review.process_file import workflow as process_file_workflow
from workflows.events import StartEvent


MOCK_CHECKING_DATA = {
    "bank_name": "Test Bank",
    "account_number": "****5678",
    "routing_number": "123456789",
    "statement_period_start": "2024-01-01",
    "statement_period_end": "2024-01-31",
    "opening_balance": 5000.00,
    "closing_balance": 5250.00,
    "total_deposits": 1500.00,
    "total_withdrawals": 1250.00,
    "transactions": [
        {
            "date": "2024-01-15",
            "description": "Direct Deposit - Payroll",
            "amount": 1500.00,
            "category": "Income",
        },
        {
            "date": "2024-01-20",
            "description": "Electric Company",
            "amount": -150.00,
            "category": "Utilities",
        },
    ],
    "fees": [
        {
            "date": "2024-01-31",
            "description": "Monthly Service Fee",
            "amount": -12.00,
            "category": "Fee",
        }
    ],
}


@pytest.mark.asyncio
async def test_process_file_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")

    if fake is None:
        warnings.warn(
            "Skipping test because it cannot be mocked. "
            "Set `FAKE_LLAMA_CLOUD=true` in your environment to enable this test..."
        )
        return

    # Stub extraction to return valid mock data
    fake.extract.stub_run(matcher=None, data=MOCK_CHECKING_DATA)

    file_id = fake.files.preload(path="tests/files/test.pdf")
    result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))

    assert result is not None
    assert isinstance(result, str)
    assert len(result) == 7


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    result = await metadata_workflow.run(start_event=StartEvent())

    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION

    expected_schema = FinancialStatementData.model_json_schema()
    expected_schema = jsonref.replace_refs(expected_schema, proxies=False)
    assert result.json_schema == expected_schema
