import hashlib
import logging
import os
import tempfile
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
    SplitConfig,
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

SplitConfigAnnotation = Annotated[
    SplitConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="split",
        label="Document Splitting",
        description="Categories for splitting multi-document packets into individual statements",
    ),
]

ClassifyConfigAnnotation = Annotated[
    ClassifyConfig,
    ResourceConfig(
        config_file="configs/config.json",
        path_selector="classify",
        label="Document Classification",
        description="Rules for classifying financial statement types",
    ),
]


class FileEvent(StartEvent):
    file_id: str


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class SplitJobStartedEvent(Event):
    pass


class SplitCompletedEvent(Event):
    segments: list[dict[str, Any]]


class SegmentProcessedEvent(Event):
    pass


class AllSegmentsProcessedEvent(Event):
    pass


class ExtractedEvent(Event):
    data: ExtractedData


class ExtractedInvalidEvent(Event):
    """Event for extraction results that failed validation."""

    data: ExtractedData[dict[str, Any]]


class SegmentInfo(BaseModel):
    """Information about a document segment."""

    category: str
    pages: list[int]
    file_id: str | None = None
    extract_job_id: str | None = None


class ExtractionState(BaseModel):
    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    split_job_id: str | None = None
    segments: list[SegmentInfo] = []
    current_segment_index: int = 0
    extracted_ids: list[str] = []


def get_presentation_schema(
    extract_checking: ExtractCheckingConfig,
    extract_credit_card: ExtractCreditCardConfig,
    extract_brokerage: ExtractBrokerageConfig,
) -> dict[str, Any]:
    """Create union presentation schema from all extraction configs."""
    return create_union_schema(
        {
            "checking": extract_checking.json_schema,
            "credit_card": extract_credit_card.json_schema,
            "brokerage": extract_brokerage.json_schema,
        },
        discriminator_field="statement_type",
    )


class ProcessFileWorkflow(Workflow):
    """Process financial statement packets by splitting, classifying, and extracting data from each document."""

    @step()
    async def start_split(
        self,
        event: FileEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        split_config: SplitConfigAnnotation,
    ) -> SplitJobStartedEvent:
        """Download document packet and start splitting into individual statements."""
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
            async with client.stream("GET", file_url.url) as response:
                with open(file_path, "wb") as f:
                    async for chunk in response.aiter_bytes():
                        f.write(chunk)

        logger.info(f"Downloaded file {filename}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Downloaded {filename}, splitting into documents...")
        )

        # Compute file hash
        file_content = open(file_path, "rb").read()
        file_hash = hashlib.sha256(file_content).hexdigest()

        # Start split job
        categories = [
            {"name": cat.name, "description": cat.description}
            for cat in split_config.categories
        ]

        split_job = await llama_cloud_client.beta.split.create(
            categories=categories,
            document_input={"type": "file_id", "value": file_id},
        )

        # Save state
        async with ctx.store.edit_state() as state:
            state.file_id = file_id
            state.file_path = file_path
            state.filename = filename
            state.file_hash = file_hash
            state.split_job_id = split_job.id

        return SplitJobStartedEvent()

    @step()
    async def complete_split(
        self,
        event: SplitJobStartedEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
    ) -> SplitCompletedEvent:
        """Wait for split to complete and prepare segments for processing."""
        state = await ctx.store.get_state()

        completed_job = await llama_cloud_client.beta.split.wait_for_completion(
            state.split_job_id,
            polling_interval=1.0,
        )

        segments = completed_job.result.segments if completed_job.result else []
        logger.info(f"Split completed: {len(segments)} segments found")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Found {len(segments)} documents in packet")
        )

        # Store segment info
        async with ctx.store.edit_state() as state:
            state.segments = [
                SegmentInfo(category=seg.category, pages=seg.pages)
                for seg in segments
            ]
            state.current_segment_index = 0

        return SplitCompletedEvent(
            segments=[{"category": seg.category, "pages": seg.pages} for seg in segments]
        )

    @step()
    async def process_segment(
        self,
        event: SplitCompletedEvent | SegmentProcessedEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        classify_config: ClassifyConfigAnnotation,
        extract_checking: ExtractCheckingConfig,
        extract_credit_card: ExtractCreditCardConfig,
        extract_brokerage: ExtractBrokerageConfig,
    ) -> SegmentProcessedEvent | AllSegmentsProcessedEvent:
        """Classify and extract data from the current segment."""
        state = await ctx.store.get_state()

        if state.current_segment_index >= len(state.segments):
            return AllSegmentsProcessedEvent()

        segment = state.segments[state.current_segment_index]
        logger.info(f"Processing segment {state.current_segment_index + 1}/{len(state.segments)}: {segment.category}")

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Processing document {state.current_segment_index + 1}/{len(state.segments)} ({segment.category})",
            )
        )

        # Upload segment pages as a new file for classification/extraction
        segment_file = await llama_cloud_client.files.create(
            file_id=state.file_id,
            purpose="extract",
            pages=segment.pages,
            external_file_id=f"{state.filename}_segment_{state.current_segment_index}",
        )

        # Classify the segment to confirm/refine category
        rules = [
            ClassifierRuleParam(type=rule.type, description=rule.description)
            for rule in classify_config.rules
        ]

        classify_job = await llama_cloud_client.classifier.jobs.create(
            file_ids=[segment_file.id],
            rules=rules,
            mode=classify_config.settings.mode,
        )
        await llama_cloud_client.classifier.wait_for_completion(classify_job.id)
        classify_result = await llama_cloud_client.classifier.jobs.get_results(classify_job.id)

        # Determine document type from classification
        doc_type = segment.category  # Default to split category
        if classify_result.items and classify_result.items[0].result:
            doc_type = classify_result.items[0].result.type
            logger.info(f"Classified as: {doc_type}")

        # Select extraction schema based on document type
        extract_config: ExtractConfig
        if doc_type == "checking":
            extract_config = extract_checking
        elif doc_type == "credit_card":
            extract_config = extract_credit_card
        elif doc_type == "brokerage":
            extract_config = extract_brokerage
        else:
            # Default to checking if unknown
            logger.warning(f"Unknown document type '{doc_type}', defaulting to checking")
            doc_type = "checking"
            extract_config = extract_checking

        # Run extraction
        extract_job = await llama_cloud_client.extraction.run(
            config=extract_config.settings.model_dump(),
            data_schema=extract_config.json_schema,
            file_id=segment_file.id,
            project_id=project_id,
        )

        await llama_cloud_client.extraction.jobs.wait_for_completion(extract_job.id)

        extracted_result = await llama_cloud_client.extraction.jobs.get_result(
            extract_job.id
        )
        extract_run = await llama_cloud_client.extraction.runs.get(
            run_id=extracted_result.run_id
        )

        # Create presentation schema and validate data
        presentation_schema = get_presentation_schema(
            extract_checking, extract_credit_card, extract_brokerage
        )
        schema_class = get_extraction_schema(presentation_schema)
        field_metadata = extract_run.extraction_metadata.get("field_metadata", {})

        # Validate with presentation schema (adds statement_type discriminator)
        validated_data = schema_class.model_validate({
            "statement_type": doc_type,
            **extract_run.data,
        })

        # Create ExtractedData with validated model
        segment_hash = hashlib.sha256(
            f"{state.file_hash}_{state.current_segment_index}".encode()
        ).hexdigest()

        extracted_event: ExtractedEvent | ExtractedInvalidEvent
        try:
            data = ExtractedData.create(
                data=validated_data,
                file_name=f"{state.filename} - {doc_type} ({state.current_segment_index + 1})",
                file_id=segment_file.id,
                file_hash=segment_hash,
                field_metadata=field_metadata,
            )
            extracted_event = ExtractedEvent(data=data)
        except InvalidExtractionData as e:
            logger.error(f"Invalid extraction data: {e}")
            extracted_event = ExtractedInvalidEvent(data=e.invalid_item)

        # Stream extracted event
        ctx.write_event_to_stream(extracted_event)

        # Remove past data for this segment and save new data
        extracted_data = extracted_event.data
        await llama_cloud_client.beta.agent_data.delete_by_query(
            deployment_name=agent_name or "_public",
            collection=EXTRACTED_DATA_COLLECTION,
            filter={"file_hash": {"eq": segment_hash}},
        )

        item = await llama_cloud_client.beta.agent_data.agent_data(
            data=extracted_data.model_dump(),
            deployment_name=agent_name or "_public",
            collection=EXTRACTED_DATA_COLLECTION,
        )

        logger.info(f"Saved extraction for segment {state.current_segment_index + 1}")

        # Update state for next segment
        async with ctx.store.edit_state() as state:
            state.extracted_ids.append(item.id)
            state.current_segment_index += 1

        return SegmentProcessedEvent()

    @step()
    async def finish(
        self,
        event: AllSegmentsProcessedEvent,
        ctx: Context[ExtractionState],
    ) -> StopEvent:
        """Complete processing and return results."""
        state = await ctx.store.get_state()

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Completed processing {len(state.extracted_ids)} documents",
            )
        )

        return StopEvent(result=state.extracted_ids)


workflow = ProcessFileWorkflow(timeout=None)
