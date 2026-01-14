import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated, Literal

import httpx
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services import LlamaExtract
from llama_cloud_services.beta.agent_data import (
    AsyncAgentDataClient,
    ExtractedData,
)
from llama_cloud_services.beta.classifier.client import LlamaClassify
from llama_cloud_services.extract import SourceText
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource

from .clients import (
    get_data_client,
    get_llama_classify,
    get_llama_cloud_client,
    get_llama_extract,
)
from .config import (
    BROKERAGE_STATEMENT,
    CHECKING_STATEMENT,
    CLASSIFICATION_RULES,
    CREDIT_CARD_STATEMENT,
    EXTRACT_CONFIG,
    EXTRACTION_SCHEMAS,
    FinancialStatementData,
    StatementType,
)

logger = logging.getLogger(__name__)


class FileEvent(StartEvent):
    file_id: str


class DownloadFileEvent(Event):
    pass


class FileDownloadedEvent(Event):
    pass


class ClassifiedEvent(Event):
    statement_type: StatementType


class ExtractedEvent(Event):
    data: ExtractedData[FinancialStatementData]


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class ExtractionState(BaseModel):
    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    statement_type: StatementType | None = None


class ProcessFileWorkflow(Workflow):
    """
    Process financial statements: classify document type and extract data using the appropriate schema.
    """

    @step()
    async def run_file(self, event: FileEvent, ctx: Context[ExtractionState]) -> DownloadFileEvent:
        logger.info(f"Processing file {event.file_id}")
        async with ctx.store.edit_state() as state:
            state.file_id = event.file_id
        return DownloadFileEvent()

    @step()
    async def download_file(
        self,
        event: DownloadFileEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[AsyncLlamaCloud, Resource(get_llama_cloud_client)],
    ) -> FileDownloadedEvent:
        """Download the file from cloud storage."""
        state = await ctx.store.get_state()
        if state.file_id is None:
            raise ValueError("File ID is not set")

        file_metadata = await llama_cloud_client.files.get_file(id=state.file_id)
        file_url = await llama_cloud_client.files.read_file_content(state.file_id)

        temp_dir = tempfile.gettempdir()
        filename = file_metadata.name
        file_path = os.path.join(temp_dir, filename)

        logger.info(f"Downloading file to {file_path}")
        async with httpx.AsyncClient() as client:
            async with client.stream("GET", file_url.url) as response:
                with open(file_path, "wb") as f:
                    async for chunk in response.aiter_bytes():
                        f.write(chunk)

        file_content = Path(file_path).read_bytes()
        file_hash = hashlib.sha256(file_content).hexdigest()

        async with ctx.store.edit_state() as state:
            state.file_path = file_path
            state.filename = filename
            state.file_hash = file_hash

        return FileDownloadedEvent()

    @step()
    async def classify_document(
        self,
        event: FileDownloadedEvent,
        ctx: Context[ExtractionState],
        classifier: Annotated[LlamaClassify, Resource(get_llama_classify)],
    ) -> ClassifiedEvent:
        """Classify the document to determine statement type."""
        state = await ctx.store.get_state()
        if state.file_id is None:
            raise ValueError("File ID is not set")

        ctx.write_event_to_stream(
            Status(level="info", message=f"Classifying document {state.filename}")
        )

        results = await classifier.aclassify_file_ids(
            rules=CLASSIFICATION_RULES,
            file_ids=[state.file_id],
        )

        if not results.items or results.items[0].result is None:
            raise ValueError(f"Classification failed for file {state.filename}")

        classification = results.items[0].result
        statement_type: StatementType = classification.type  # type: ignore[assignment]

        logger.info(
            f"Classified {state.filename} as {statement_type} "
            f"(confidence: {classification.confidence:.2%})"
        )
        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Identified as {statement_type.replace('_', ' ')} (confidence: {classification.confidence:.0%})",
            )
        )

        async with ctx.store.edit_state() as state:
            state.statement_type = statement_type

        return ClassifiedEvent(statement_type=statement_type)

    @step()
    async def extract_data(
        self,
        event: ClassifiedEvent,
        ctx: Context[ExtractionState],
        extractor: Annotated[LlamaExtract, Resource(get_llama_extract)],
    ) -> ExtractedEvent:
        """Extract data using the schema appropriate for the document type."""
        state = await ctx.store.get_state()
        if state.file_path is None or state.filename is None:
            raise ValueError("File path or filename is not set")

        extraction_schema = EXTRACTION_SCHEMAS[event.statement_type]

        ctx.write_event_to_stream(
            Status(level="info", message=f"Extracting data from {state.filename}")
        )

        source_text = SourceText(file=state.file_path, filename=state.filename)
        extraction_result = await extractor.aextract(
            data_schema=extraction_schema,
            files=source_text,
            config=EXTRACT_CONFIG,
        )

        logger.info(f"Extracted data from {state.filename}")

        # Build presentation data from raw extraction result
        presentation_data = self._build_presentation_data_from_raw(
            event.statement_type, extraction_result.data
        )

        field_metadata = extraction_result.extraction_metadata.get("field_metadata", {})

        data = ExtractedData.create(
            data=presentation_data,
            file_id=state.file_id,
            file_name=state.filename,
            file_hash=state.file_hash,
            field_metadata=field_metadata,
        )

        return ExtractedEvent(data=data)

    def _build_presentation_data_from_raw(
        self,
        statement_type: StatementType,
        raw_data: dict,
    ) -> FinancialStatementData:
        """Build the unified presentation schema from raw extraction data."""
        if statement_type == CHECKING_STATEMENT:
            return FinancialStatementData.model_construct(
                statement_type=statement_type,
                checking_statement=raw_data,
            )
        elif statement_type == CREDIT_CARD_STATEMENT:
            return FinancialStatementData.model_construct(
                statement_type=statement_type,
                credit_card_statement=raw_data,
            )
        elif statement_type == BROKERAGE_STATEMENT:
            return FinancialStatementData.model_construct(
                statement_type=statement_type,
                brokerage_statement=raw_data,
            )
        raise ValueError(f"Unknown statement type: {statement_type}")

    @step()
    async def save_extracted_data(
        self,
        event: ExtractedEvent,
        ctx: Context[ExtractionState],
        data_client: Annotated[AsyncAgentDataClient, Resource(get_data_client)],
    ) -> StopEvent:
        """Save the extracted data to agent data storage."""
        state = await ctx.store.get_state()

        # Remove past data for the same file hash to avoid duplicates
        if event.data.file_hash:
            await data_client.delete(
                filter={"file_hash": {"eq": event.data.file_hash}},
            )
            logger.info(f"Removed previous data for file hash {event.data.file_hash}")

        item = await data_client.create_item(event.data)

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Saved extracted {state.statement_type} data for {event.data.file_name}",
            )
        )

        return StopEvent(result=item.id)


workflow = ProcessFileWorkflow(timeout=None)
