from typing import Any

import jsonref
from workflows import Workflow, step
from workflows.events import StartEvent, StopEvent

from .config import EXTRACTED_DATA_COLLECTION, FinancialStatementData


class MetadataResponse(StopEvent):
    json_schema: dict[str, Any]
    extracted_data_collection: str


class MetadataWorkflow(Workflow):
    """
    Exposes configuration to the UI: JSON schema for financial statement data and collection name.
    """

    @step
    async def get_metadata(self, _: StartEvent) -> MetadataResponse:
        json_schema = FinancialStatementData.model_json_schema()
        json_schema = jsonref.replace_refs(json_schema, proxies=False)
        return MetadataResponse(
            json_schema=json_schema,
            extracted_data_collection=EXTRACTED_DATA_COLLECTION,
        )


workflow = MetadataWorkflow(timeout=None)
