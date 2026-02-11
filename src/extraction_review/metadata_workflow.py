from typing import Annotated, Any

import jsonref
from workflows import Workflow, step
from workflows.events import StartEvent, StopEvent
from workflows.resource import ResourceConfig

from .config import EXTRACTED_DATA_COLLECTION, ExtractConfig, create_union_schema

DISCRIMINATOR_FIELD = "statement_type"


class MetadataResponse(StopEvent):
    json_schema: dict[str, Any]
    extracted_data_collection: str
    # For multi-schema workflows: individual schemas by document type
    schemas: dict[str, dict[str, Any]] | None = None
    discriminator_field: str | None = None


class MetadataWorkflow(Workflow):
    """Provide extraction schemas and configuration for the financial statement review interface."""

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
                description="Schema for extracting checking account statement data",
            ),
        ],
        extract_credit_card: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract-credit-card",
                label="Credit Card Statement Schema",
                description="Schema for extracting credit card statement data",
            ),
        ],
        extract_brokerage: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract-brokerage",
                label="Brokerage Statement Schema",
                description="Schema for extracting brokerage statement data",
            ),
        ],
    ) -> MetadataResponse:
        """Return the combined schema and storage settings for the review interface."""
        # Build individual schemas map
        schemas = {
            "checking": extract_checking.json_schema,
            "credit_card": extract_credit_card.json_schema,
            "brokerage": extract_brokerage.json_schema,
        }

        # Create union schema with discriminator
        union_schema = create_union_schema(schemas, discriminator_field=DISCRIMINATOR_FIELD)
        json_schema = jsonref.replace_refs(union_schema, proxies=False)

        # Also resolve refs in individual schemas
        resolved_schemas = {
            name: jsonref.replace_refs(schema, proxies=False)
            for name, schema in schemas.items()
        }

        return MetadataResponse(
            json_schema=json_schema,
            extracted_data_collection=EXTRACTED_DATA_COLLECTION,
            schemas=resolved_schemas,
            discriminator_field=DISCRIMINATOR_FIELD,
        )


workflow = MetadataWorkflow(timeout=None)
