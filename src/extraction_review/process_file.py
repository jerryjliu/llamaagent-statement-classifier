import logging
from typing import Annotated, Any, Literal

from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.beta.extracted_data import ExtractedData, InvalidExtractionData
from llama_cloud.types.file_query_params import Filter
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import agent_name, get_llama_cloud_client, project_id
from .config import EXTRACTED_DATA_COLLECTION, ExtractConfig, SplitConfig, get_extraction_schema

logger = logging.getLogger(__name__)

DISCRIMINATOR_FIELD = "statement_type"


class FileEvent(StartEvent):
    """Start processing a financial statement packet."""

    file_id: str
    file_hash: str | None = None


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class SplitJobStartedEvent(Event):
    """Split job has been started."""

    pass


class SegmentsReadyEvent(Event):
    """All segments have been identified and are ready for extraction."""

    pass


class ExtractedEvent(Event):
    data: ExtractedData


class ExtractedInvalidEvent(Event):
    """Event for extraction results that failed validation."""

    data: ExtractedData[dict[str, Any]]


class SegmentState(BaseModel):
    """State for a single segment being processed."""

    category: str
    pages: list[int]


class ProcessingState(BaseModel):
    file_id: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    split_job_id: str | None = None
    segments: list[SegmentState] = []


class ProcessFileWorkflow(Workflow):
    """Process financial statement packets by splitting, classifying, and extracting data."""

    @step()
    async def start_split(
        self,
        event: FileEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        split_config: Annotated[
            SplitConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="split",
                label="Document Splitting",
                description="Categories for splitting financial statement packets",
            ),
        ],
    ) -> SplitJobStartedEvent:
        """Split the document packet into individual statements."""
        file_id = event.file_id
        logger.info(f"Processing file {file_id}")

        # Get file metadata
        files = await llama_cloud_client.files.query(
            filter=Filter(file_ids=[file_id])
        )
        file_metadata = files.items[0]
        filename = file_metadata.name
        file_hash = event.file_hash or file_metadata.external_file_id

        ctx.write_event_to_stream(
            Status(level="info", message=f"Splitting document packet: {filename}")
        )

        # Build categories for split API
        categories = [
            {"name": cat.name, "description": cat.description}
            for cat in split_config.categories
        ]

        # Start split job
        split_job = await llama_cloud_client.beta.split.create(
            categories=categories,
            document_input={"type": "file_id", "value": file_id},
            splitting_strategy=split_config.settings.splitting_strategy.model_dump(),
            project_id=project_id,
        )

        async with ctx.store.edit_state() as state:
            state.file_id = file_id
            state.filename = filename
            state.file_hash = file_hash
            state.split_job_id = split_job.id

        return SplitJobStartedEvent()

    @step()
    async def process_split_results(
        self,
        event: SplitJobStartedEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
    ) -> SegmentsReadyEvent:
        """Wait for split to complete and prepare segments for extraction."""
        state = await ctx.store.get_state()

        # Wait for split job
        completed_job = await llama_cloud_client.beta.split.wait_for_completion(
            state.split_job_id,
            polling_interval=2.0,
        )

        if completed_job.result is None:
            raise ValueError(f"Split job {state.split_job_id} failed")

        segments = completed_job.result.segments
        logger.info(f"Split complete: found {len(segments)} segments")

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Found {len(segments)} document(s) in packet",
            )
        )

        # Initialize segment states
        segment_states = [
            SegmentState(category=seg.category, pages=seg.pages)
            for seg in segments
        ]
        async with ctx.store.edit_state() as s:
            s.segments = segment_states

        return SegmentsReadyEvent()

    @step()
    async def extract_all_segments(
        self,
        event: SegmentsReadyEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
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
    ) -> StopEvent:
        """Extract data from each segment and save results."""
        state = await ctx.store.get_state()

        extract_configs = {
            "checking": extract_checking,
            "credit_card": extract_credit_card,
            "brokerage": extract_brokerage,
        }

        result_ids: list[str] = []

        for segment_index, segment in enumerate(state.segments):
            extract_config = extract_configs.get(segment.category)
            if extract_config is None:
                logger.warning(f"Unknown category: {segment.category}, skipping")
                continue

            # Convert pages to page_range string (1-indexed, same as split output)
            page_range = ",".join(str(p) for p in segment.pages)

            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Extracting {segment.category} statement (pages {page_range})",
                )
            )

            # Start extraction job with page range
            config_dict = extract_config.settings.model_dump()
            config_dict["page_range"] = page_range

            extract_job = await llama_cloud_client.extraction.run(
                config=config_dict,
                data_schema=extract_config.json_schema,
                file_id=state.file_id,
                project_id=project_id,
            )

            # Wait for extraction job
            await llama_cloud_client.extraction.jobs.wait_for_completion(extract_job.id)

            # Get extraction result
            extracted_result = await llama_cloud_client.extraction.jobs.get_result(
                extract_job.id
            )
            extract_run = await llama_cloud_client.extraction.runs.get(
                run_id=extracted_result.run_id
            )

            # Create schema with discriminator
            schema_class = get_extraction_schema(
                extract_config.json_schema,
                discriminator_field=DISCRIMINATOR_FIELD,
                discriminator_value=segment.category,
            )

            # Validate and create ExtractedData
            extracted_event: ExtractedEvent | ExtractedInvalidEvent
            try:
                segment_filename = f"{state.filename} (pages {page_range})"
                segment_hash = f"{state.file_hash}_{segment_index}" if state.file_hash else None

                data = ExtractedData.from_extraction_result(
                    result=extract_run,
                    schema=schema_class,
                    file_name=segment_filename,
                    file_id=state.file_id,
                    file_hash=segment_hash,
                )
                extracted_event = ExtractedEvent(data=data)
            except InvalidExtractionData as e:
                logger.error(f"Error validating extracted data: {e}", exc_info=True)
                extracted_event = ExtractedInvalidEvent(data=e.invalid_item)

            # Stream the extracted event to client
            ctx.write_event_to_stream(extracted_event)

            # Save extracted data
            extracted_data = extracted_event.data
            data_dict = extracted_data.model_dump()

            # Remove past data for this segment when reprocessing
            segment_hash = f"{state.file_hash}_{segment_index}" if state.file_hash else None
            if segment_hash is not None:
                delete_result = await llama_cloud_client.beta.agent_data.delete_by_query(
                    deployment_name=agent_name or "_public",
                    collection=EXTRACTED_DATA_COLLECTION,
                    filter={"file_hash": {"eq": segment_hash}},
                )
                if delete_result.deleted_count > 0:
                    logger.info(
                        f"Removed {delete_result.deleted_count} existing record(s) for segment"
                    )

            # Save the new data
            item = await llama_cloud_client.beta.agent_data.agent_data(
                data=data_dict,
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
            )
            result_ids.append(item.id)

            logger.info(f"Recorded extracted data for {segment.category} statement")
            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Extracted {segment.category} statement successfully",
                )
            )

        return StopEvent(result=result_ids)


workflow = ProcessFileWorkflow(timeout=None)
