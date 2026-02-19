import json
import warnings
from pathlib import Path

import pytest
from extraction_review.clients import fake
from extraction_review.config import (
    DISCRIMINATOR_FIELD,
    EXTRACTED_DATA_COLLECTION,
)
from extraction_review.metadata_workflow import MetadataResponse
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import FileEvent
from extraction_review.process_file import workflow as process_file_workflow
from workflows.events import StartEvent


def get_extraction_schemas() -> dict:
    """Load all extraction schemas from the config file."""
    config_path = Path(__file__).parent.parent / "configs" / "config.json"
    config = json.loads(config_path.read_text())
    return {
        "checking": config["extract-checking"]["json_schema"],
        "credit-card": config["extract-credit-card"]["json_schema"],
        "brokerage": config["extract-brokerage"]["json_schema"],
    }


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

    # Result should be a list of agent data IDs
    assert result is not None
    assert isinstance(result, list)
    assert len(result) > 0
    # Each ID is a 7-character alphanumeric string
    for item_id in result:
        assert isinstance(item_id, str)
        assert len(item_id) == 7


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    result = await metadata_workflow.run(start_event=StartEvent())

    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION
    assert result.discriminator_field == DISCRIMINATOR_FIELD

    # Should have individual schemas for each statement type
    schemas = get_extraction_schemas()
    assert result.schemas is not None
    assert result.schemas == schemas

    # Union schema should have the discriminator field
    assert result.json_schema is not None
    assert DISCRIMINATOR_FIELD in result.json_schema["properties"]
    assert result.json_schema["properties"][DISCRIMINATOR_FIELD]["enum"] == [
        "checking",
        "credit-card",
        "brokerage",
    ]
