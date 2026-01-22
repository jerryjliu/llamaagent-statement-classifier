import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from llama_cloud import ExtractRun
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services import LlamaExtract
from llama_cloud_services.beta.agent_data import AsyncAgentDataClient, ExtractedData
from llama_cloud_services.beta.classifier.client import LlamaClassify
from llama_cloud_services.extract import SourceText
from pydantic import BaseModel, ValidationError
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
    CLASSIFICATION_RULES,
    EXTRACT_CONFIG,
    BrokerageStatementSchema,
    CheckingStatementSchema,
    CreditCardStatementSchema,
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


class ExtractedInvalidEvent(Event):
    data: ExtractedData[dict[str, Any]]


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class ExtractionState(BaseModel):
    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    statement_type: StatementType = "unknown"


SCHEMA_MAP: dict[StatementType, type[BaseModel]] = {
    "checking": CheckingStatementSchema,
    "credit_card": CreditCardStatementSchema,
    "brokerage": BrokerageStatementSchema,
}


class ProcessFileWorkflow(Workflow):
    """Classify financial statements and extract structured data for review."""

    @step()
    async def receive_file(self, event: FileEvent, ctx: Context[ExtractionState]) -> DownloadFileEvent:
        """Receive the uploaded financial statement."""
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
        """Retrieve the document from cloud storage."""
        state = await ctx.store.get_state()
        if state.file_id is None:
            raise ValueError("File ID is not set")

        file_metadata = await llama_cloud_client.files.get_file(id=state.file_id)
        file_url = await llama_cloud_client.files.read_file_content(state.file_id)

        temp_dir = tempfile.gettempdir()
        filename = file_metadata.name
        file_path = os.path.join(temp_dir, filename)

        logger.info(f"Downloading file {filename}")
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
        """Identify the statement type: checking, credit card, or brokerage."""
        state = await ctx.store.get_state()
        if state.file_id is None:
            raise ValueError("File ID is not set")

        ctx.write_event_to_stream(
            Status(level="info", message=f"Classifying document {state.filename}")
        )

        result = await classifier.aclassify_file_ids(
            file_ids=[state.file_id],
            rules=CLASSIFICATION_RULES,
        )

        statement_type: StatementType = "unknown"
        if result.items and result.items[0].result:
            classified_type = result.items[0].result.type
            if classified_type in ("checking", "credit_card", "brokerage"):
                statement_type = classified_type
            logger.info(f"Classified as {classified_type} with confidence {result.items[0].result.confidence}")

        async with ctx.store.edit_state() as state:
            state.statement_type = statement_type

        ctx.write_event_to_stream(
            Status(level="info", message=f"Document classified as {statement_type}")
        )

        return ClassifiedEvent(statement_type=statement_type)

    @step()
    async def extract_data(
        self,
        event: ClassifiedEvent,
        ctx: Context[ExtractionState],
        extractor: Annotated[LlamaExtract, Resource(get_llama_extract)],
    ) -> ExtractedEvent | ExtractedInvalidEvent:
        """Extract structured fields using the appropriate schema."""
        state = await ctx.store.get_state()
        if state.file_path is None or state.filename is None:
            raise ValueError("File path or filename is not set")

        statement_type = event.statement_type
        extraction_schema = SCHEMA_MAP.get(statement_type)

        if extraction_schema is None:
            ctx.write_event_to_stream(
                Status(level="warning", message="Unknown statement type, using checking schema as default")
            )
            extraction_schema = CheckingStatementSchema
            statement_type = "checking"

        ctx.write_event_to_stream(
            Status(level="info", message=f"Extracting {statement_type} statement data")
        )

        source_text = SourceText(file=state.file_path, filename=state.filename)

        extraction_result: ExtractRun = await extractor.aextract(
            data_schema=extraction_schema, files=source_text, config=EXTRACT_CONFIG
        )

        field_metadata = extraction_result.extraction_metadata.get("field_metadata", {})
        nested_field_metadata = {f"{statement_type}.{k}": v for k, v in field_metadata.items()}

        # Validate and build the combined presentation schema
        try:
            validated_data = extraction_schema.model_validate(extraction_result.data)
            financial_data = FinancialStatementData(
                statement_type=statement_type,
                checking=validated_data if statement_type == "checking" else None,
                credit_card=validated_data if statement_type == "credit_card" else None,
                brokerage=validated_data if statement_type == "brokerage" else None,
            )
            extracted_data: ExtractedData[Any] = ExtractedData.create(
                data=financial_data,
                file_id=state.file_id,
                file_name=state.filename,
                file_hash=state.file_hash,
                field_metadata=nested_field_metadata,
            )
            return ExtractedEvent(data=extracted_data)
        except ValidationError as e:
            logger.warning(f"Extraction data validation failed: {e}")
            # Store raw data for manual review - ensure it's a plain dict
            raw_extraction = extraction_result.data
            if isinstance(raw_extraction, BaseModel):
                raw_extraction = raw_extraction.model_dump()
            raw_data = {
                "statement_type": statement_type,
                statement_type: raw_extraction,
            }
            invalid_data: ExtractedData[dict[str, Any]] = ExtractedData.create(
                data=raw_data,
                file_id=state.file_id,
                file_name=state.filename,
                file_hash=state.file_hash,
                field_metadata=nested_field_metadata,
            )
            return ExtractedInvalidEvent(data=invalid_data)

    @step()
    async def save_extracted_data(
        self,
        event: ExtractedEvent | ExtractedInvalidEvent,
        ctx: Context[ExtractionState],
        data_client: Annotated[AsyncAgentDataClient, Resource(get_data_client)],
    ) -> StopEvent:
        """Save extracted data for human review and correction."""
        logger.info(f"Saving extracted data for {event.data.file_name}")

        # Remove past data when reprocessing the same file
        if event.data.file_hash:
            await data_client.delete(
                filter={"file_hash": {"eq": event.data.file_hash}}
            )

        item_id = await data_client.create_item(event.data)

        ctx.write_event_to_stream(
            Status(level="info", message=f"Extraction complete for {event.data.file_name}")
        )

        return StopEvent(result=item_id.id)


workflow = ProcessFileWorkflow(timeout=None)
