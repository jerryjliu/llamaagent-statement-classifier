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


# ResourceConfig type aliases for each extraction schema
ExtractCheckingConfig = Annotated[
    ExtractConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="extract-checking",
        label="Checking Statement Extraction",
        description="Schema for extracting data from checking account statements",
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
        description="Schema for extracting data from brokerage account statements",
    ),
]

ClassifyConfigAnnotation = Annotated[
    ClassifyConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="classify",
        label="Statement Classification",
        description="Rules for classifying financial statement types",
    ),
]


async def get_union_presentation_schema(
    extract_checking: ExtractCheckingConfig,
    extract_credit_card: ExtractCreditCardConfig,
    extract_brokerage: ExtractBrokerageConfig,
) -> JsonSchema:
    """Create union presentation schema from all financial statement extraction configs."""
    union = create_union_schema(
        {
            "checking": extract_checking.json_schema,
            "credit-card": extract_credit_card.json_schema,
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
    """Classify financial statements and extract structured data for review."""

    @step()
    async def start_classification(
        self,
        event: FileEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        classify_config: ClassifyConfigAnnotation,
    ) -> ClassifyJobStartedEvent:
        """Download document and start classification job."""
        file_id = event.file_id
        logger.info(f"Running file {file_id}")

        # Download file from cloud storage
        files = await llama_cloud_client.files.query(
            filter=Filter(file_ids=[file_id])
        )
        file_metadata = files.items[0]
        file_url = await llama_cloud_client.files.get(file_id=file_id)

        temp_dir = tempfile.gettempdir()
        filename = file_metadata.name
        file_path = os.path.join(temp_dir, filename)
        client = httpx.AsyncClient()
        logger.info(f"Downloading file {file_url.url} to {file_path}")

        async with client.stream("GET", file_url.url) as response:
            with open(file_path, "wb") as f:
                async for chunk in response.aiter_bytes():
                    f.write(chunk)
        logger.info(f"Downloaded file {file_url.url} to {file_path}")

        # Hash the file content for deduplication
        file_content = Path(file_path).read_bytes()
        file_hash = hashlib.sha256(file_content).hexdigest()

        ctx.write_event_to_stream(
            Status(level="info", message=f"Classifying document: {filename}")
        )

        # Build classification rules from config
        rules = [
            ClassifierRuleParam(type=rule.type, description=rule.description)
            for rule in classify_config.rules
        ]

        # Start classification job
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

        # Wait for classification job to complete
        await llama_cloud_client.classifier.wait_for_completion(state.classify_job_id)

        # Get classification results
        result = await llama_cloud_client.classifier.jobs.get_results(
            state.classify_job_id
        )

        # Get the classification result for our file
        item = result.items[0]
        if item.result is None:
            raise ValueError(f"Classification failed for file {state.filename}")

        statement_type = item.result.type
        logger.info(
            f"Classified {state.filename} as {statement_type} "
            f"(confidence: {item.result.confidence})"
        )
        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Identified as {statement_type} statement",
            )
        )

        # Save classification result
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
        """Start extraction using the schema for the classified document type."""
        state = await ctx.store.get_state()

        # Select the appropriate extraction config based on classification
        extract_configs = {
            "checking": extract_checking,
            "credit-card": extract_credit_card,
            "brokerage": extract_brokerage,
        }
        extract_config = extract_configs[event.statement_type]

        logger.info(f"Extracting data from {state.filename} using {event.statement_type} schema")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Extracting data from {state.filename}")
        )

        # Start extraction job
        extract_job = await llama_cloud_client.extraction.run(
            config=extract_config.settings.model_dump(),
            data_schema=extract_config.json_schema,
            file_id=state.file_id,
            project_id=project_id,
        )

        # Save extraction job ID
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
        presentation_schema: Annotated[
            JsonSchema, Resource(get_union_presentation_schema)
        ],
    ) -> StopEvent:
        """Wait for extraction to complete, validate results, and save for review."""
        state = await ctx.store.get_state()

        # Wait for extraction job to complete
        await llama_cloud_client.extraction.jobs.wait_for_completion(
            state.extract_job_id
        )

        # Get extraction result
        extracted_result = await llama_cloud_client.extraction.jobs.get_result(
            state.extract_job_id
        )
        extract_run = await llama_cloud_client.extraction.runs.get(
            run_id=extracted_result.run_id
        )

        # Validate and parse extraction result using union schema
        extracted_event: ExtractedEvent | ExtractedInvalidEvent
        try:
            logger.info(f"Extracted data: {extracted_result}")

            # Get field metadata for citations
            field_metadata = extract_run.extraction_metadata.get("field_metadata", {})

            # Build presentation data with discriminator field
            # Extraction was validated against the type-specific schema;
            # union schema is for presentation only, so we create a model
            # that validates just the discriminator
            presentation_data = {
                "statement_type": state.statement_type,
                **extract_run.data,
            }

            # Create a minimal model just to wrap the data properly
            schema_class = get_extraction_schema(presentation_schema.to_dict())
            validated_data = schema_class.model_construct(**presentation_data)

            # Create ExtractedData with presentation schema
            data = ExtractedData.create(
                data=validated_data,
                file_id=state.file_id,
                file_name=state.filename,
                file_hash=state.file_hash,
                field_metadata=field_metadata,
            )
            extracted_event = ExtractedEvent(data=data)
        except InvalidExtractionData as e:
            logger.error(f"Error validating extracted data: {e}", exc_info=True)
            extracted_event = ExtractedInvalidEvent(data=e.invalid_item)
        except Exception as e:
            logger.error(
                f"Error extracting data from file {state.filename}: {e}",
                exc_info=True,
            )
            ctx.write_event_to_stream(
                Status(
                    level="error",
                    message=f"Error extracting data from file {state.filename}: {e}",
                )
            )
            raise e

        # Stream the extracted event to client
        ctx.write_event_to_stream(extracted_event)

        # Save extracted data for review
        extracted_data = extracted_event.data
        data_dict = extracted_data.model_dump()

        # Remove past data when reprocessing the same file
        if extracted_data.file_hash is not None:
            await llama_cloud_client.beta.agent_data.delete_by_query(
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
                filter={
                    "file_hash": {
                        "eq": extracted_data.file_hash,
                    },
                },
            )
        logger.info(
            f"Removing past data for file {extracted_data.file_name} with hash {extracted_data.file_hash}"
        )

        # Save the new data
        item = await llama_cloud_client.beta.agent_data.agent_data(
            data=data_dict,
            deployment_name=agent_name or "_public",
            collection=EXTRACTED_DATA_COLLECTION,
        )
        logger.info(
            f"Recorded extracted data for file {extracted_data.file_name or ''}"
        )
        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Recorded extracted data for file {extracted_data.file_name or ''}",
            )
        )
        return StopEvent(result=item.id)


workflow = ProcessFileWorkflow(timeout=None)
