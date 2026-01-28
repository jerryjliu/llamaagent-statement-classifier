from typing import Annotated, Any

import jsonref
from workflows import Workflow, step
from workflows.events import StartEvent, StopEvent
from workflows.resource import Resource

from .config import EXTRACTED_DATA_COLLECTION, JsonSchema
from .process_file import get_union_presentation_schema


class MetadataResponse(StopEvent):
    # Given a JSON _object_ schema, the UI will dynamically generate (editable) form
    # rendering the extracted data
    json_schema: dict[str, Any]
    extracted_data_collection: str


class MetadataWorkflow(Workflow):
    """Provide extraction schema and configuration to the workflow editor."""

    @step
    async def get_metadata(
        self,
        _: StartEvent,
        extraction_schema: Annotated[
            JsonSchema, Resource(get_union_presentation_schema)
        ],
    ) -> MetadataResponse:
        """Return the data schema and storage settings for the review interface."""
        schema_dict = extraction_schema.to_dict()
        json_schema = jsonref.replace_refs(schema_dict, proxies=False)
        return MetadataResponse(
            json_schema=json_schema,
            extracted_data_collection=EXTRACTED_DATA_COLLECTION,
        )


workflow = MetadataWorkflow(timeout=None)
