from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class EmbeddingServiceSettings(BaseSettings):
    """
    Settings for Embedding Service.
    
    NOTE: This service is for local development/testing.
    For production, use Triton Inference Server.
    The API format is designed to be compatible with Triton.
    """
    service_name: str = "embedding-service"
    service_version: str = "0.1.0"
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8001, env="PORT")
    
    # OpenAI settings (not used in local mode, kept for compatibility)
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    embedding_model: str = Field(
        default="text-embedding-3-small",
        env="EMBEDDING_MODEL",
        description="OpenAI model name (not used when USE_LOCAL_MODEL=true)"
    )
    
    # Local model settings
    use_local_model: bool = Field(
        default=False,
        env="USE_LOCAL_MODEL",
        description="Use local sentence-transformers model instead of OpenAI"
    )
    local_model_name: str = Field(
        default="jinaai/jina-embeddings-v4",
        env="LOCAL_MODEL_NAME",
        description="HuggingFace model name for local inference. "
                   "jina-embeddings-v4: 2048 dimensions, supports up to 32K tokens. "
                   "NOTE: Changing model requires rebuilding FAISS index in search-api."
    )
    
    # Processing settings
    batch_size: int = Field(
        default=32,
        env="BATCH_SIZE",
        ge=1,
        le=256,
        description="Batch size for embedding generation"
    )
    max_text_length: int = Field(
        default=8191,
        env="MAX_TEXT_LENGTH",
        ge=1,
        le=100000,
        description="Maximum text length in characters"
    )
    
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = '.env'
        case_sensitive = False


settings = EmbeddingServiceSettings()

