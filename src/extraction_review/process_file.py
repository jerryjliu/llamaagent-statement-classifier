import hashlib
import logging
import os
import tempfile
from typing import Annotated, Literal

import httpx
from llama_cloud import ExtractRun
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services.beta.agent_data import (
    AsyncAgentDataClient,
    ExtractedData,
)
from llama_cloud_services.beta.classifier.client import LlamaClassify
from llama_cloud_services.extract import LlamaExtract, SourceText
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
    CLASSIFICATION_RULES,
    EXTRACT_CONFIG,
    SCHEMA_MAP,
    BrokerageStatementSchema,
    CheckingStatementSchema,
    CreditCardStatementSchema,
    FinancialStatementSchema,
    StatementType,
)

logger = logging.getLogger(__name__)


# --- Events ---


class FileEvent(StartEvent):
    file_id: str


class DownloadFileEvent(Event):
    pass


class FileDownloadedEvent(Event):
    pass


class ClassifiedEvent(Event):
    statement_type: StatementType
    confidence: float


class ExtractedEvent(Event):
    data: ExtractedData[FinancialStatementSchema]


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


# --- State ---


class ExtractionState(BaseModel):
    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    statement_type: StatementType | None = None


# --- Workflow ---


class ProcessFileWorkflow(Workflow):
    """
    Processes financial statements by classifying the document type
    and extracting data using the appropriate schema.
    """

    @step()
    async def run_file(
        self, event: FileEvent, ctx: Context[ExtractionState]
    ) -> DownloadFileEvent:
        logger.info(f"Starting processing for file {event.file_id}")
        async with ctx.store.edit_state() as state:
            state.file_id = event.file_id
        return DownloadFileEvent()

    @step()
    async def download_file(
        self,
        event: DownloadFileEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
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
        ctx.write_event_to_stream(
            Status(level="info", message=f"Downloading {filename}")
        )

        async with httpx.AsyncClient() as client:
            async with client.stream("GET", file_url.url) as response:
                with open(file_path, "wb") as f:
                    async for chunk in response.aiter_bytes():
                        f.write(chunk)

        # Compute file hash for deduplication
        with open(file_path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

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
        """Classify the document to determine which schema to use."""
        state = await ctx.store.get_state()
        if state.file_path is None:
            raise ValueError("File path is not set")

        logger.info(f"Classifying document {state.filename}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Identifying document type for {state.filename}")
        )

        results = await classifier.aclassify(
            rules=CLASSIFICATION_RULES,
            files=[state.file_path],
        )

        classification = results.items[0]
        if classification.result is None:
            raise ValueError(f"Classification failed for {state.filename}")

        statement_type: StatementType = classification.result.type  # type: ignore[assignment]
        confidence = classification.result.confidence or 0.0

        logger.info(
            f"Document classified as {statement_type} with confidence {confidence:.2f}"
        )
        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Identified as {statement_type.replace('_', ' ')} ({confidence:.0%} confidence)",
            )
        )

        async with ctx.store.edit_state() as state:
            state.statement_type = statement_type

        return ClassifiedEvent(statement_type=statement_type, confidence=confidence)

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

        schema_class = SCHEMA_MAP[event.statement_type]

        logger.info(f"Extracting data using {schema_class.__name__}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Extracting data from {state.filename}")
        )

        source_text = SourceText(file=state.file_path, filename=state.filename)
        result: ExtractRun = await extractor.aextract(
            data_schema=schema_class,
            files=source_text,
            config=EXTRACT_CONFIG,
        )

        # Transform extracted data to unified presentation schema
        extracted_data = schema_class.model_validate(result.data)
        field_metadata = result.extraction_metadata.get("field_metadata", {})

        presentation_data = self._build_presentation_data(
            event.statement_type, extracted_data
        )

        data = ExtractedData.create(
            data=presentation_data,
            file_id=state.file_id,
            file_name=state.filename,
            file_hash=state.file_hash,
            field_metadata=self._remap_field_metadata(
                event.statement_type, field_metadata
            ),
        )

        return ExtractedEvent(data=data)

    def _remap_field_metadata(
        self,
        statement_type: StatementType,
        field_metadata: dict,
    ) -> dict:
        """Remap field metadata paths to match the presentation schema structure."""
        if not field_metadata:
            return {}

        prefix_map = {
            "checking_statement": "checking",
            "credit_card_statement": "credit_card",
            "brokerage_statement": "brokerage",
        }
        prefix = prefix_map[statement_type]

        remapped = {"statement_type": field_metadata.get("statement_type", {})}
        for key, value in field_metadata.items():
            remapped[f"{prefix}.{key}"] = value

        return remapped

    def _build_presentation_data(
        self,
        statement_type: StatementType,
        extracted_data: CheckingStatementSchema
        | CreditCardStatementSchema
        | BrokerageStatementSchema,
    ) -> FinancialStatementSchema:
        """Build unified presentation schema from extracted data."""
        if statement_type == "checking_statement":
            return FinancialStatementSchema(
                statement_type=statement_type,
                checking=extracted_data,  # type: ignore[arg-type]
            )
        elif statement_type == "credit_card_statement":
            return FinancialStatementSchema(
                statement_type=statement_type,
                credit_card=extracted_data,  # type: ignore[arg-type]
            )
        else:
            return FinancialStatementSchema(
                statement_type=statement_type,
                brokerage=extracted_data,  # type: ignore[arg-type]
            )

    @step()
    async def save_extracted_data(
        self,
        event: ExtractedEvent,
        ctx: Context[ExtractionState],
        data_client: Annotated[AsyncAgentDataClient, Resource(get_data_client)],
    ) -> StopEvent:
        """Save the extracted data to agent data storage."""
        state = await ctx.store.get_state()

        logger.info(f"Saving extracted data for {event.data.file_name}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Saving results for {event.data.file_name}")
        )

        # Remove previous data for the same file (deduplication)
        if state.file_hash:
            await data_client.delete(
                filter={"file_hash": {"eq": state.file_hash}}
            )

        item = await data_client.create_item(event.data)

        ctx.write_event_to_stream(
            Status(level="info", message="Processing complete")
        )

        return StopEvent(result=item.id)


workflow = ProcessFileWorkflow(timeout=None)
