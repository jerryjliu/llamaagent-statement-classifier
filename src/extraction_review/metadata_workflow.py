from typing import Annotated, Any

import jsonref
from workflows import Workflow, step
from workflows.events import StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .config import (
    EXTRACTED_DATA_COLLECTION,
    ExtractConfig,
    JsonSchema,
    create_union_schema,
)

# Type aliases matching process_file.py
ExtractCheckingConfig = Annotated[
    ExtractConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="extract-checking",
        label="Checking Statement Extraction",
        description="Schema for extracting data from bank checking/savings account statements",
    ),
]

ExtractCreditCardConfig = Annotated[
    ExtractConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="extract-credit-card",
        label="Credit Card Statement Extraction",
        description="Schema for extracting data from credit card statements",
    ),
]

ExtractBrokerageConfig = Annotated[
    ExtractConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="extract-brokerage",
        label="Brokerage Statement Extraction",
        description="Schema for extracting data from brokerage/investment account statements",
    ),
]


def get_union_presentation_schema(
    extract_checking: ExtractCheckingConfig,
    extract_credit_card: ExtractCreditCardConfig,
    extract_brokerage: ExtractBrokerageConfig,
) -> JsonSchema:
    """Create union presentation schema combining all financial statement types."""
    union = create_union_schema(
        {
            "checking": extract_checking.json_schema,
            "credit_card": extract_credit_card.json_schema,
            "brokerage": extract_brokerage.json_schema,
        },
        discriminator_field="statement_type",
    )
    return JsonSchema.model_validate(union)


class MetadataResponse(StopEvent):
    json_schema: dict[str, Any]
    extracted_data_collection: str


class MetadataWorkflow(Workflow):
    """Provide extraction schema and configuration to the workflow editor."""

    @step
    async def get_metadata(
        self,
        _: StartEvent,
        presentation_schema: Annotated[JsonSchema, Resource(get_union_presentation_schema)],
    ) -> MetadataResponse:
        """Return the unified data schema for all financial statement types."""
        schema_dict = presentation_schema.to_dict()
        json_schema = jsonref.replace_refs(schema_dict, proxies=False)
        return MetadataResponse(
            json_schema=json_schema,
            extracted_data_collection=EXTRACTED_DATA_COLLECTION,
        )


workflow = MetadataWorkflow(timeout=None)
