from typing import Annotated, Any

from workflows import Workflow, step
from workflows.events import StartEvent, StopEvent
from workflows.resource import ResourceConfig

from .config import (
    DISCRIMINATOR_FIELD,
    EXTRACTED_DATA_COLLECTION,
    ExtractConfig,
)
from .json_util import create_union_schema


class MetadataResponse(StopEvent):
    json_schema: dict[str, Any]
    extracted_data_collection: str
    # For multi-schema workflows: individual schemas by document type
    schemas: dict[str, dict[str, Any]] | None = None
    discriminator_field: str | None = None


class MetadataWorkflow(Workflow):
    """Provide extraction schemas and configuration for the review interface."""

    @step
    async def get_metadata(
        self,
        _: StartEvent,
        extract_checking: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract-checking",
                label="Checking Statement Schema",
                description="Fields to extract from bank checking account statements",
            ),
        ],
        extract_credit_card: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract-credit-card",
                label="Credit Card Statement Schema",
                description="Fields to extract from credit card billing statements",
            ),
        ],
        extract_brokerage: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract-brokerage",
                label="Brokerage Statement Schema",
                description="Fields to extract from investment account statements",
            ),
        ],
    ) -> MetadataResponse:
        """Return the data schemas and storage settings for the review interface."""
        schemas = {
            "checking": extract_checking.json_schema,
            "credit-card": extract_credit_card.json_schema,
            "brokerage": extract_brokerage.json_schema,
        }
        union_schema = create_union_schema(schemas, discriminator_field=DISCRIMINATOR_FIELD)

        return MetadataResponse(
            json_schema=union_schema,
            schemas=schemas,
            discriminator_field=DISCRIMINATOR_FIELD,
            extracted_data_collection=EXTRACTED_DATA_COLLECTION,
        )


workflow = MetadataWorkflow(timeout=None)
