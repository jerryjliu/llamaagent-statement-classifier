"""
Tests for the financial statement extraction workflow.
"""

import pytest
import warnings

from extraction_review.clients import fake

from extraction_review.config import EXTRACTED_DATA_COLLECTION
from extraction_review.schemas import FinancialStatementData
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
    # load a file to the mock LlamaCloud server and retrieve its file id
    if fake is not None:
        file_id = fake.files.preload(path="tests/files/test.pdf")
    else:
        warnings.warn(
            "Skipping test because it cannot be mocked. Set `FAKE_LLAMA_CLOUD=true` in your environment to enable this test..."
        )
        return
    result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))
    assert result is not None
    # all generated agent data IDs are alphanumeric strings with 7 characters
    assert isinstance(result, str)
    assert len(result) == 7


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    result = await metadata_workflow.run(start_event=StartEvent())
    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION
    # Schema is returned with $refs expanded via jsonref
    assert "properties" in result.json_schema
    assert "document_type" in result.json_schema["properties"]
    assert "checking_statement" in result.json_schema["properties"]
    assert "credit_card_statement" in result.json_schema["properties"]
    assert "brokerage_statement" in result.json_schema["properties"]
