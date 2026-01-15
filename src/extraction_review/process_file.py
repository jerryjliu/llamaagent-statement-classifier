import asyncio
import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from llama_cloud import ExtractRun
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services.beta.agent_data import (
    AsyncAgentDataClient,
    ExtractedData,
    InvalidExtractionData,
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
    EXTRACTION_SCHEMA_MAP,
)
from .schemas import FinancialStatementData

logger = logging.getLogger(__name__)


class FileEvent(StartEvent):
    file_id: str


class DownloadFileEvent(Event):
    pass


class FileDownloadedEvent(Event):
    pass


class ClassifiedEvent(Event):
    document_type: str


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class ExtractedEvent(Event):
    data: ExtractedData


class ExtractedInvalidEvent(Event):
    data: ExtractedData[dict[str, Any]]


class ExtractionState(BaseModel):
    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    document_type: str | None = None
    file_hash: str | None = None


class ProcessFileWorkflow(Workflow):
    """Classify financial statements and extract structured data for review."""

    @step()
    async def run_file(self, event: FileEvent, ctx: Context) -> DownloadFileEvent:
        """Start processing the uploaded financial statement."""
        logger.info(f"Running file {event.file_id}")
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
        """Retrieve the document from cloud storage for processing."""
        state = await ctx.store.get_state()
        if state.file_id is None:
            raise ValueError("File ID is not set")

        file_metadata = await llama_cloud_client.files.get_file(id=state.file_id)
        file_url = await llama_cloud_client.files.read_file_content(state.file_id)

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

        # Compute file hash for deduplication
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
        """Classify the document as checking, credit card, or brokerage statement."""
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

        item = results.items[0]
        if item.result is None:
            raise ValueError(f"Classification failed for file {state.file_id}")

        document_type = item.result.type
        logger.info(
            f"Classified {state.filename} as {document_type} "
            f"(confidence: {item.result.confidence:.2f})"
        )

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Identified as {document_type.replace('_', ' ')}",
            )
        )

        async with ctx.store.edit_state() as state:
            state.document_type = document_type

        return ClassifiedEvent(document_type=document_type)

    @step()
    async def extract_data(
        self,
        event: ClassifiedEvent,
        ctx: Context[ExtractionState],
        extractor: Annotated[LlamaExtract, Resource(get_llama_extract)],
    ) -> ExtractedEvent | ExtractedInvalidEvent:
        """Extract structured data using the schema for this document type."""
        state = await ctx.store.get_state()
        if state.file_path is None or state.filename is None:
            raise ValueError("File path or filename is not set")
        if state.document_type is None:
            raise ValueError("Document type is not set")

        extraction_schema = EXTRACTION_SCHEMA_MAP.get(state.document_type)
        if extraction_schema is None:
            raise ValueError(f"Unknown document type: {state.document_type}")

        source_text = SourceText(
            file=state.file_path,
            filename=state.filename,
        )

        logger.info(f"Extracting data from {state.filename} using {extraction_schema.__name__}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Extracting data from {state.filename}")
        )

        extracted_result: ExtractRun = await extractor.aextract(
            data_schema=extraction_schema,
            files=source_text,
            config=EXTRACT_CONFIG,
        )

        # Transform extraction result to unified presentation schema
        logger.info(f"Extracted data: {extracted_result}")
        # Use construct to allow raw extraction data which may have imperfect nested structures
        extracted_data = extraction_schema.model_construct(**extracted_result.data)

        # Build the unified presentation schema
        presentation_data = FinancialStatementData(
            document_type=state.document_type,  # type: ignore[arg-type]
            checking_statement=extracted_data if state.document_type == "checking_statement" else None,
            credit_card_statement=extracted_data if state.document_type == "credit_card_statement" else None,
            brokerage_statement=extracted_data if state.document_type == "brokerage_statement" else None,
        )

        # Extract field_metadata for citations and confidence scores
        field_metadata = extracted_result.extraction_metadata.get("field_metadata", {})

        # Remap field_metadata keys to match presentation schema structure
        remapped_metadata = {}
        type_prefix = state.document_type
        for key, value in field_metadata.items():
            remapped_metadata[f"{type_prefix}.{key}"] = value

        try:
            data = ExtractedData.create(
                data=presentation_data,
                file_id=state.file_id,
                file_name=state.filename,
                file_hash=state.file_hash,
                field_metadata=remapped_metadata,
            )
            return ExtractedEvent(data=data)
        except InvalidExtractionData as e:
            logger.error(f"Error validating extracted data: {e}", exc_info=True)
            return ExtractedInvalidEvent(data=e.invalid_item)

    @step()
    async def record_extracted_data(
        self,
        event: ExtractedEvent | ExtractedInvalidEvent,
        ctx: Context,
        data_client: Annotated[AsyncAgentDataClient, Resource(get_data_client)],
    ) -> StopEvent:
        """Save extracted data for human review and correction."""
        logger.info(f"Recording extracted data for file {event.data.file_name}")
        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Saving extracted data for {event.data.file_name}",
            )
        )

        # Remove past data when reprocessing the same file
        if event.data.file_hash:
            await data_client.delete(
                filter={
                    "file_hash": {
                        "eq": event.data.file_hash,
                    },
                },
            )
            logger.info(
                f"Removed past data for file {event.data.file_name} "
                f"with hash {event.data.file_hash}"
            )

        # Save the new data
        item_id = await data_client.create_item(event.data)
        return StopEvent(result=item_id.id)


workflow = ProcessFileWorkflow(timeout=None)

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    async def main():
        file = await get_llama_cloud_client().files.upload_file(
            upload_file=Path("test.pdf").open("rb")
        )
        await workflow.run(start_event=FileEvent(file_id=file.id))

    asyncio.run(main())
