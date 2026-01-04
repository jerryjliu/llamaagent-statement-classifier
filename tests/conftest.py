import os

# Set fake cloud environment before any imports
os.environ["FAKE_LLAMA_CLOUD"] = "true"
os.environ["LLAMA_CLOUD_API_KEY"] = "test-api-key"
