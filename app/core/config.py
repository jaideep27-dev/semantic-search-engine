from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

base_config = SettingsConfigDict(
    env_file="./.env", extra="ignore", env_ignore_empty=True
)


class LLMSettings(BaseSettings):
    LLM_PROVIDER: Literal["ollama", "gemini"]
    LLM_MODEL: str
    LLM_API_KEY: SecretStr | None = None

    model_config = base_config


class EmbeddingSettings(LLMSettings):
    OUTPUT_DIMENSIONALITY: int
    EMBEDDING_MODEL_PROVIDER: Literal["ollama", "gemini"]
    EMBEDDING_MODEL: str
    CHUNK_SIZE: int
    CHUNK_OVERLAP: int
    BATCH_SIZE: int
    MAX_CONCURRENT_EMBEDDING_MODEL_REQUESTS: int
    DELAY_BETWEEN_REQUESTS: float

    model_config = base_config


class VectorStoreSettings(BaseSettings):
    INDEX_HOST: str
    VECTOR_STORE_API_KEY: SecretStr
    VECTOR_STORE_NAME: str

    model_config = base_config


llm_settings = LLMSettings()
vector_store_settings = VectorStoreSettings()
embedding_settings = EmbeddingSettings()
