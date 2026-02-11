"""
Tests for the financial statement processing workflow.
"""

import json
import warnings
from pathlib import Path

import pytest
from extraction_review.clients import fake
from extraction_review.config import EXTRACTED_DATA_COLLECTION
from extraction_review.metadata_workflow import MetadataResponse
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import FileEvent
from extraction_review.process_file import workflow as process_file_workflow
from workflows.events import StartEvent


def load_config() -> dict:
    """Load the full configuration from config.json."""
    config_path = Path(__file__).parent.parent / "configs" / "config.json"
    return json.loads(config_path.read_text())


def get_union_schema() -> dict:
    """Build the expected union schema from individual schemas."""
    config = load_config()
    schemas = {
        "checking": config["extract-checking"]["json_schema"],
        "credit_card": config["extract-credit-card"]["json_schema"],
        "brokerage": config["extract-brokerage"]["json_schema"],
    }

    # Build union properties from all schemas
    all_properties = {}
    for schema in schemas.values():
        for prop_name, prop_def in schema.get("properties", {}).items():
            if prop_name not in all_properties:
                all_properties[prop_name] = prop_def

    return {
        "type": "object",
        "properties": {
            "statement_type": {
                "type": "string",
                "enum": list(schemas.keys()),
                "description": "Type of document that was extracted",
            },
            **all_properties,
        },
        "required": ["statement_type"],
    }


@pytest.mark.asyncio
async def test_process_file_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test processing a financial statement packet through split and extract."""
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")

    if fake is None:
        warnings.warn(
            "Skipping test because it cannot be mocked. "
            "Set `FAKE_LLAMA_CLOUD=true` in your environment to enable this test..."
        )
        return

    # Load a test file - the fake server will handle split and extract
    file_id = fake.files.preload(path="tests/files/test.pdf")

    result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))

    # Result should be a list of agent data IDs (one per extracted segment)
    assert result is not None
    assert isinstance(result, list)
    assert len(result) > 0
    # Each ID should be an alphanumeric string with 7 characters
    for item_id in result:
        assert isinstance(item_id, str)
        assert len(item_id) == 7


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    """Test that metadata workflow returns the combined schema."""
    result = await metadata_workflow.run(start_event=StartEvent())

    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION

    # Should have the discriminator field and schemas
    assert result.discriminator_field == "statement_type"
    assert result.schemas is not None
    assert "checking" in result.schemas
    assert "credit_card" in result.schemas
    assert "brokerage" in result.schemas

    # Union schema should have discriminator enum
    assert "statement_type" in result.json_schema["properties"]
    assert result.json_schema["properties"]["statement_type"]["enum"] == [
        "checking",
        "credit_card",
        "brokerage",
    ]
