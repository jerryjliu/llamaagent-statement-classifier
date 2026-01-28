import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.beta.extracted_data import ExtractedData, InvalidExtractionData
from llama_cloud.types.classifier.classifier_rule_param import ClassifierRuleParam
from llama_cloud.types.file_query_params import Filter
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import agent_name, get_llama_cloud_client, project_id
from .config import (
    EXTRACTED_DATA_COLLECTION,
    ClassifyConfig,
    ExtractConfig,
    JsonSchema,
    create_union_schema,
    get_extraction_schema,
)

logger = logging.getLogger(__name__)

# Type aliases for ResourceConfig annotations
ExtractCheckingConfig = Annotated[
    ExtractConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="extract-checking",
        label="Checking Statement Extraction",
        description="Schema for extracting data from checking/bank account statements",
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
        description="Schema for extracting data from brokerage/investment statements",
    ),
]

ClassifyRulesConfig = Annotated[
    ClassifyConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="classify",
        label="Document Classification",
        description="Rules for classifying financial statement types",
    ),
]


async def get_union_presentation_schema(
    extract_checking: ExtractCheckingConfig,
    extract_credit_card: ExtractCreditCardConfig,
    extract_brokerage: ExtractBrokerageConfig,
) -> JsonSchema:
    """Create union presentation schema from all extraction configs."""
    union = create_union_schema(
        {
            "checking": extract_checking.json_schema,
            "credit_card": extract_credit_card.json_schema,
            "brokerage": extract_brokerage.json_schema,
        },
        discriminator_field="statement_type",
    )
    return JsonSchema.model_validate(union)


class FileEvent(StartEvent):
    file_id: str


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class ClassifyJobStartedEvent(Event):
    pass


class ClassifiedEvent(Event):
    statement_type: str


class ExtractJobStartedEvent(Event):
    pass


class ExtractedEvent(Event):
    data: ExtractedData


class ExtractedInvalidEvent(Event):
    """Event for extraction results that failed validation."""

    data: ExtractedData[dict[str, Any]]


class ExtractionState(BaseModel):
    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    classify_job_id: str | None = None
    statement_type: str | None = None
    extract_job_id: str | None = None


class ProcessFileWorkflow(Workflow):
    """Classify and extract data from financial statements (checking, credit card, or brokerage)."""

    @step()
    async def start_classification(
        self,
        event: FileEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        classify_config: ClassifyRulesConfig,
    ) -> ClassifyJobStartedEvent:
        """Download document and start classification job."""
        file_id = event.file_id
        logger.info(f"Processing file {file_id}")

        # Download file from cloud storage
        files = await llama_cloud_client.files.query(
            filter=Filter(file_ids=[file_id])
        )
        file_metadata = files.items[0]
        file_url = await llama_cloud_client.files.get(file_id=file_id)

        temp_dir = tempfile.gettempdir()
        filename = file_metadata.name
        file_path = os.path.join(temp_dir, filename)

        async with httpx.AsyncClient() as client:
            logger.info(f"Downloading file {file_url.url}")
            async with client.stream("GET", file_url.url) as response:
                with open(file_path, "wb") as f:
                    async for chunk in response.aiter_bytes():
                        f.write(chunk)

        # Compute file hash for deduplication
        file_content = Path(file_path).read_bytes()
        file_hash = hashlib.sha256(file_content).hexdigest()

        ctx.write_event_to_stream(
            Status(level="info", message=f"Classifying document: {filename}")
        )

        # Start classification job
        rules = [
            ClassifierRuleParam(type=rule.type, description=rule.description)
            for rule in classify_config.rules
        ]
        classify_job = await llama_cloud_client.classifier.jobs.create(
            file_ids=[file_id],
            rules=rules,
            mode=classify_config.settings.mode,
        )

        # Save state
        async with ctx.store.edit_state() as state:
            state.file_id = file_id
            state.file_path = file_path
            state.filename = filename
            state.file_hash = file_hash
            state.classify_job_id = classify_job.id

        return ClassifyJobStartedEvent()

    @step()
    async def complete_classification(
        self,
        event: ClassifyJobStartedEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
    ) -> ClassifiedEvent:
        """Wait for classification to complete and determine document type."""
        state = await ctx.store.get_state()

        await llama_cloud_client.classifier.wait_for_completion(state.classify_job_id)
        results = await llama_cloud_client.classifier.jobs.get_results(
            state.classify_job_id
        )

        # Get the classification result
        item = results.items[0]
        if item.result is None:
            raise ValueError(f"Classification failed for file {state.filename}")

        statement_type = item.result.type
        logger.info(f"Document classified as: {statement_type}")

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Document identified as: {statement_type.replace('_', ' ')} statement",
            )
        )

        async with ctx.store.edit_state() as state:
            state.statement_type = statement_type

        return ClassifiedEvent(statement_type=statement_type)

    @step()
    async def start_extraction(
        self,
        event: ClassifiedEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        extract_checking: ExtractCheckingConfig,
        extract_credit_card: ExtractCreditCardConfig,
        extract_brokerage: ExtractBrokerageConfig,
    ) -> ExtractJobStartedEvent:
        """Start extraction with the appropriate schema based on document type."""
        state = await ctx.store.get_state()

        # Select extraction config based on classification
        config_map = {
            "checking": extract_checking,
            "credit_card": extract_credit_card,
            "brokerage": extract_brokerage,
        }
        extract_config = config_map[event.statement_type]

        ctx.write_event_to_stream(
            Status(level="info", message=f"Extracting data from {state.filename}")
        )

        extract_job = await llama_cloud_client.extraction.run(
            config=extract_config.settings.model_dump(),
            data_schema=extract_config.json_schema,
            file_id=state.file_id,
            project_id=project_id,
        )

        async with ctx.store.edit_state() as state:
            state.extract_job_id = extract_job.id

        return ExtractJobStartedEvent()

    @step()
    async def complete_extraction(
        self,
        event: ExtractJobStartedEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        extract_checking: ExtractCheckingConfig,
        extract_credit_card: ExtractCreditCardConfig,
        extract_brokerage: ExtractBrokerageConfig,
    ) -> StopEvent:
        """Wait for extraction to complete, validate results, and save for review."""
        state = await ctx.store.get_state()

        await llama_cloud_client.extraction.jobs.wait_for_completion(state.extract_job_id)

        extracted_result = await llama_cloud_client.extraction.jobs.get_result(
            state.extract_job_id
        )
        extract_run = await llama_cloud_client.extraction.runs.get(
            run_id=extracted_result.run_id
        )

        # Select the appropriate schema for validation
        config_map = {
            "checking": extract_checking,
            "credit_card": extract_credit_card,
            "brokerage": extract_brokerage,
        }
        extract_config = config_map[state.statement_type]

        # Validate using from_extraction_result, then add discriminator
        extracted_event: ExtractedEvent | ExtractedInvalidEvent
        try:
            schema_class = get_extraction_schema(extract_config.json_schema)
            data = ExtractedData.from_extraction_result(
                result=extract_run,
                schema=schema_class,
                file_name=state.filename,
                file_id=state.file_id,
                file_hash=state.file_hash,
            )
            # Add discriminator field to the extracted data
            data.data["statement_type"] = state.statement_type
            extracted_event = ExtractedEvent(data=data)
        except InvalidExtractionData as e:
            logger.error(f"Error validating extracted data: {e}", exc_info=True)
            e.invalid_item.data["statement_type"] = state.statement_type
            extracted_event = ExtractedInvalidEvent(data=e.invalid_item)

        ctx.write_event_to_stream(extracted_event)

        # Remove previous data for this file hash
        extracted_data = extracted_event.data
        if extracted_data.file_hash is not None:
            await llama_cloud_client.beta.agent_data.delete_by_query(
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
                filter={"file_hash": {"eq": extracted_data.file_hash}},
            )

        # Save new data
        item = await llama_cloud_client.beta.agent_data.agent_data(
            data=extracted_data.model_dump(),
            deployment_name=agent_name or "_public",
            collection=EXTRACTED_DATA_COLLECTION,
        )

        logger.info(f"Saved extracted data for {state.filename}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Saved extracted data for {state.filename}")
        )

        return StopEvent(result=item.id)


workflow = ProcessFileWorkflow(timeout=None)
