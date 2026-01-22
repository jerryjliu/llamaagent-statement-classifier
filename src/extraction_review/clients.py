import os

import httpx
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services import LlamaExtract
from llama_cloud_services.beta.agent_data import AsyncAgentDataClient, ExtractedData
from llama_cloud_services.beta.classifier.client import LlamaClassify

from .config import EXTRACTED_DATA_COLLECTION, FinancialStatementData
from .testing_utils import FakeLlamaCloudServer

agent_name = os.getenv("LLAMA_DEPLOY_DEPLOYMENT_NAME")
api_key = os.getenv("LLAMA_CLOUD_API_KEY")
base_url = os.getenv("LLAMA_CLOUD_BASE_URL")
project_id = os.getenv("LLAMA_DEPLOY_PROJECT_ID")

if os.getenv("FAKE_LLAMA_CLOUD"):
    fake: FakeLlamaCloudServer | None = FakeLlamaCloudServer().install()
else:
    fake = None


def get_llama_extract() -> LlamaExtract:
    """Document extractor for parsing and extracting structured fields."""
    return LlamaExtract(api_key=api_key, base_url=base_url, project_id=project_id)


def get_llama_classify() -> LlamaClassify:
    """Document classifier for identifying statement types."""
    return LlamaClassify(client=get_llama_cloud_client(), project_id=project_id)


def get_data_client() -> AsyncAgentDataClient[ExtractedData[FinancialStatementData]]:
    """Storage for extracted financial statement data."""
    return AsyncAgentDataClient(
        deployment_name=agent_name,
        collection=EXTRACTED_DATA_COLLECTION,
        type=ExtractedData[FinancialStatementData],
        client=get_llama_cloud_client(),
    )


def get_llama_cloud_client() -> AsyncLlamaCloud:
    """Cloud services connection for file storage and processing."""
    return AsyncLlamaCloud(
        base_url=base_url,
        token=api_key,
        httpx_client=httpx.AsyncClient(
            timeout=60, headers={"Project-Id": project_id} if project_id else None
        ),
    )
