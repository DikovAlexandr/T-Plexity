"""Configuration settings for the hybrid search application."""

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class Config:
    """Application configuration settings."""
    
    # Document Processing
    MESSAGES_PATH: str = os.getenv("MESSAGES_PATH", "all_messages.jsonl")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    
    # Text Splitting
    SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]
    
    # Embeddings
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "ai-forever/FRIDA"
    )
    
    # Search Parameters
    DEFAULT_K: int = int(os.getenv("DEFAULT_K", "5"))
    DEFAULT_ALPHA: float = float(os.getenv("DEFAULT_ALPHA", "0.7"))
    RETRIEVAL_MULTIPLIER: int = 2  # Retrieve k*2 results for vector search
    TOP_N_FOR_LLM: int = int(os.getenv("TOP_N_FOR_LLM", "5"))  # Number of top documents to send to LLM
    
    # LLM API Configuration
    LLM_BASE_URL: str = os.getenv(
        "LLM_BASE_URL",
        "https://6adce28a-8257-454b-8720-8d710da80f13-agent.ai-agent.inference.cloud.ru"
    )
    
    # Chat History / Redis Configuration
    REDIS_URI: str = os.getenv("REDIS_URI", "redis://localhost:6379")
    MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "10"))
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Paths
    BASE_DIR: Path = Path(__file__).parent
    VECTOR_STORE_PATH: Optional[Path] = None  # Set if you want to persist vector store
    
    @classmethod
    def validate(cls) -> None:
        """Validate configuration settings."""
        if cls.CHUNK_SIZE <= 0:
            raise ValueError("CHUNK_SIZE must be positive")
        if cls.CHUNK_OVERLAP < 0:
            raise ValueError("CHUNK_OVERLAP must be non-negative")
        if cls.CHUNK_OVERLAP >= cls.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be less than CHUNK_SIZE")
        if not 0 <= cls.DEFAULT_ALPHA <= 1:
            raise ValueError("DEFAULT_ALPHA must be between 0 and 1")
        if cls.DEFAULT_K <= 0:
            raise ValueError("DEFAULT_K must be positive")
        if cls.TOP_N_FOR_LLM <= 0:
            raise ValueError("TOP_N_FOR_LLM must be positive")
        if not (cls.BASE_DIR / cls.MESSAGES_PATH).exists():
            raise FileNotFoundError(f"Messages file not found: {cls.MESSAGES_PATH}")
