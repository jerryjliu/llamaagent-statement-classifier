"""
Tests for the financial statement extraction workflow.
"""

import json
import warnings
from pathlib import Path

import pytest
from extraction_review.clients import fake
from extraction_review.config import EXTRACTED_DATA_COLLECTION, create_union_schema
from extraction_review.metadata_workflow import MetadataResponse
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import FileEvent
from extraction_review.process_file import workflow as process_file_workflow
from workflows.events import StartEvent


def get_union_schema() -> dict:
    """Load all extraction schemas and build the union presentation schema."""
    config_path = Path(__file__).parent.parent / "configs" / "config.json"
    config = json.loads(config_path.read_text())
    return create_union_schema(
        {
            "checking": config["extract-checking"]["json_schema"],
            "credit_card": config["extract-credit-card"]["json_schema"],
            "brokerage": config["extract-brokerage"]["json_schema"],
        },
        discriminator_field="statement_type",
    )


@pytest.mark.asyncio
async def test_process_file_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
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
    expected_schema = get_union_schema()
    assert result.json_schema == expected_schema
    # Verify the union schema has the discriminator field
    assert "statement_type" in result.json_schema["properties"]
    assert result.json_schema["properties"]["statement_type"]["enum"] == [
        "checking",
        "credit_card",
        "brokerage",
    ]
