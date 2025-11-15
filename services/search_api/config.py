from pydantic import Field
from pydantic_settings import BaseSettings


class SearchServiceSettings(BaseSettings):
    service_name: str = "search-api"
    service_version: str = "0.1.0"
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8000, env="PORT")
    
    embedding_service_url: str = Field(
        default="http://embedding-service:8001",
        env="EMBEDDING_SERVICE_URL"
    )
    
    storage_path: str = Field(default="/data/vector_store", env="STORAGE_PATH")
    
    bm25_weight: float = Field(default=0.6, env="BM25_WEIGHT")
    vector_weight: float = Field(default=0.4, env="VECTOR_WEIGHT")
    
    # Enable/disable vector search globally
    enable_vector_search: bool = Field(
        default=True,
        env="ENABLE_VECTOR_SEARCH",
        description="Enable vector search in hybrid search. Set to false to use BM25 only."
    )
    
    max_search_results: int = Field(default=50, env="MAX_SEARCH_RESULTS")
    
    # Old messages cleanup settings
    cleanup_enabled: bool = Field(
        default=False,
        env="CLEANUP_ENABLED",
        description="Enable automatic cleanup of old messages"
    )
    message_retention_days: int = Field(
        default=30,
        env="MESSAGE_RETENTION_DAYS",
        ge=1,
        description="Number of days to keep messages (for simple deletion mode)"
    )
    cleanup_mode: str = Field(
        default="delete",
        env="CLEANUP_MODE",
        description="Cleanup mode: 'delete' (simple deletion) or 'archive' (summarize and archive)"
    )
    cleanup_interval_hours: int = Field(
        default=24,
        env="CLEANUP_INTERVAL_HOURS",
        ge=1,
        description="How often to run cleanup (in hours)"
    )
    
    # Similarity-based deduplication settings
    similarity_filter_enabled: bool = Field(
        default=False,
        env="SIMILARITY_FILTER_ENABLED",
        description="Enable similarity-based deduplication to prevent adding similar messages from different channels"
    )
    similarity_threshold: float = Field(
        default=0.85,
        env="SIMILARITY_THRESHOLD",
        ge=0.0,
        le=1.0,
        description="Cosine similarity threshold (0.0-1.0). Messages with similarity above this will be considered duplicates. Higher = stricter filter."
    )
    similarity_check_limit: int = Field(
        default=1000,
        env="SIMILARITY_CHECK_LIMIT",
        ge=1,
        description="Maximum number of recent messages to check for similarity (for performance)"
    )
    
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = '.env'
        case_sensitive = False


settings = SearchServiceSettings()

