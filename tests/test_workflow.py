"""
<system>
This is an example test, based on a SEC filings use case. 
Adapt the test to your use case following the guidelines below.
</system>
<guidelines>
You can read and modify this file. 
Here are your editing permissions, which you **MUST ALWAYS** follow:

- Lines and blocks tagged with `<edit></edit>` should be ALWAYS modified to something different, based on the use case.
- Lines and blocks tagged with `<adapt></adapt>` should be adapted to the specific use case you are dealing with, but only if needed.
- If something does not have tags, it **MUST NOT** be modified.
</guidelines>
"""

import pytest
import uuid
import os

from unittest.mock import patch
# <edit>
from extraction_review.clients import fake
from extraction_review.config import (
    EXTRACTED_DATA_COLLECTION,
    FinancialStatementSchema,
    CheckingStatementSchema,
    CreditCardStatementSchema,
    BrokerageStatementSchema,
)
from extraction_review.process_file import workflow as process_file_workflow
from extraction_review.process_file import FileEvent
from extraction_review.testing_utils import RequestMatcher, SchemaMatcher
from workflows.events import StartEvent
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.metadata_workflow import MetadataResponse
# </edit>

@pytest.mark.asyncio
@patch.dict(
    os.environ, {"LLAMA_CLOUD_API_KEY": "test-api-key"}
)
# <adapt>
async def test_process_file_workflow() -> None:
    # Stub extraction to return valid data matching the schemas
    assert fake is not None, "Fake server should be enabled for tests"
    fake.extract.stub_run(
        RequestMatcher(schema=SchemaMatcher(model=CheckingStatementSchema)),
        data={"account_number": "****1234", "bank_name": "Test Bank", "transactions": []},
    )
    fake.extract.stub_run(
        RequestMatcher(schema=SchemaMatcher(model=CreditCardStatementSchema)),
        data={"account_number": "****5678", "issuer_name": "Test Card", "transactions": []},
    )
    fake.extract.stub_run(
        RequestMatcher(schema=SchemaMatcher(model=BrokerageStatementSchema)),
        data={"account_number": "****9012", "broker_name": "Test Brokerage", "holdings": [], "transactions": []},
    )

    file_id = str(uuid.uuid4())
    result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))
    assert result is not None
    assert isinstance(result, str)
    assert len(result) == 7
# </adapt>

# <adapt>
@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    result = await metadata_workflow.run(start_event=StartEvent())
    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION
    # Verify the schema contains all statement type fields
    assert "properties" in result.json_schema
    assert "statement_type" in result.json_schema["properties"]
    assert "checking" in result.json_schema["properties"]
    assert "credit_card" in result.json_schema["properties"]
    assert "brokerage" in result.json_schema["properties"]
# </adapt>