import asyncio
import json
import logging
from typing import Annotated, Any, Literal

from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.beta.extracted_data import ExtractedData, InvalidExtractionData
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import agent_name, get_llama_cloud_client, project_id
from .config import (
    DISCRIMINATOR_FIELD,
    EXTRACTED_DATA_COLLECTION,
    ExtractConfig,
    SplitConfig,
    get_extraction_schema,
)

logger = logging.getLogger(__name__)


class FileEvent(StartEvent):
    file_id: str
    file_hash: str | None = None


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class SplitJobStartedEvent(Event):
    pass


class SplitCompletedEvent(Event):
    pass


class ExtractedEvent(Event):
    data: ExtractedData


class ExtractedInvalidEvent(Event):
    """Event for extraction results that failed validation."""

    data: ExtractedData[dict[str, Any]]


class SegmentState(BaseModel):
    category: str
    pages: list[int]


class ExtractionState(BaseModel):
    file_id: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    split_job_id: str | None = None
    segments: list[SegmentState] = []
    extracted_ids: list[str] = []


class ProcessFileWorkflow(Workflow):
    """Split financial statement packets and extract data from each document type."""

    @step()
    async def start_split(
        self,
        event: FileEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        split_config: Annotated[
            SplitConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="split",
                label="Document Splitting",
                description="Categories for splitting statement packets into individual documents",
            ),
        ],
    ) -> SplitJobStartedEvent:
        """Split the statement packet into individual documents by type."""
        file_id = event.file_id
        logger.info(f"Processing file {file_id}")

        # Get file metadata
        files_response = await llama_cloud_client.files.list(file_ids=[file_id])
        file_metadata = files_response.items[0]
        filename = file_metadata.name
        file_hash = event.file_hash or file_metadata.external_file_id

        ctx.write_event_to_stream(
            Status(level="info", message=f"Splitting statement packet: {filename}")
        )

        # Start split job
        split_job = await llama_cloud_client.beta.split.create(
            categories=[
                {"name": cat.name, "description": cat.description}
                for cat in split_config.categories
            ],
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
    async def complete_split(
        self,
        event: SplitJobStartedEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
    ) -> SplitCompletedEvent:
        """Wait for split to complete and store segment info."""
        state = await ctx.store.get_state()

        completed_job = await llama_cloud_client.beta.split.wait_for_completion(
            state.split_job_id,
            polling_interval=1.0,
        )

        if completed_job.result is None:
            raise ValueError(f"Split job failed: {completed_job.error_message}")

        segments = completed_job.result.segments
        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Found {len(segments)} document(s) in the packet",
            )
        )

        # Store segment info
        async with ctx.store.edit_state() as state:
            state.segments = [
                SegmentState(category=seg.category, pages=seg.pages)
                for seg in segments
            ]

        return SplitCompletedEvent()

    @step()
    async def extract_segments(
        self,
        event: SplitCompletedEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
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
    ) -> StopEvent:
        """Extract data from each segment using the appropriate schema."""
        state = await ctx.store.get_state()

        # Map category to extraction config
        config_map = {
            "checking": extract_checking,
            "credit-card": extract_credit_card,
            "brokerage": extract_brokerage,
        }

        extracted_ids: list[str] = []

        for segment in state.segments:
            extract_config = config_map.get(segment.category)
            if extract_config is None:
                logger.warning(f"Unknown document category: {segment.category}")
                continue

            # Convert 1-indexed pages to comma-separated string for extraction
            page_range = ",".join(str(p) for p in segment.pages)

            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Extracting {segment.category} statement (pages {page_range})",
                )
            )

            # Start and wait for extraction
            extract_job = await llama_cloud_client.extraction.run(
                config={
                    **extract_config.settings.model_dump(),
                    "page_range": page_range,
                },
                data_schema=extract_config.json_schema,
                file_id=state.file_id,
                project_id=project_id,
            )

            await llama_cloud_client.extraction.jobs.wait_for_completion(
                extract_job.id
            )

            # Get extraction result
            extracted_result = await llama_cloud_client.extraction.jobs.get_result(
                extract_job.id
            )
            extract_run = await llama_cloud_client.extraction.runs.get(
                run_id=extracted_result.run_id
            )

            # Validate and create ExtractedData
            extracted_event: ExtractedEvent | ExtractedInvalidEvent
            try:
                logger.info(
                    f"Extracted data: {json.dumps(extracted_result.model_dump(), indent=2)}"
                )
                schema_class = get_extraction_schema(
                    extract_config.json_schema,
                    discriminator_field=DISCRIMINATOR_FIELD,
                    discriminator_value=segment.category,
                )
                data = ExtractedData.from_extraction_result(
                    result=extract_run,
                    schema=schema_class,
                    file_name=state.filename,
                    file_id=state.file_id,
                    file_hash=state.file_hash,
                )
                extracted_event = ExtractedEvent(data=data)
            except InvalidExtractionData as e:
                logger.error(f"Error validating extracted data: {e}", exc_info=True)
                extracted_event = ExtractedInvalidEvent(data=e.invalid_item)

            # Stream the extracted event to client
            ctx.write_event_to_stream(extracted_event)

            # Save extracted data for review
            extracted_data = extracted_event.data
            data_dict = extracted_data.model_dump()

            item = await llama_cloud_client.beta.agent_data.agent_data(
                data=data_dict,
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
            )

            extracted_ids.append(item.id)
            logger.info(f"Recorded {segment.category} statement data")
            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Saved {segment.category} statement data",
                )
            )

        # Remove any previous records for this file
        if state.file_hash is not None and extracted_ids:
            delete_result = await llama_cloud_client.beta.agent_data.delete_by_query(
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
                filter={
                    "file_hash": {"eq": state.file_hash},
                    "id": {"not_in": extracted_ids},
                },
            )
            if delete_result.deleted_count > 0:
                logger.info(
                    f"Removed {delete_result.deleted_count} previous record(s) for {state.filename}"
                )

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Processed {len(state.segments)} statement(s) from {state.filename}",
            )
        )

        return StopEvent(result=extracted_ids)


workflow = ProcessFileWorkflow(timeout=None)

if __name__ == "__main__":
    from pathlib import Path

    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    async def main():
        file = await get_llama_cloud_client().files.create(
            file=Path("test.pdf").open("rb"),
            purpose="split",
        )
        await workflow.run(start_event=FileEvent(file_id=file.id))

    asyncio.run(main())
