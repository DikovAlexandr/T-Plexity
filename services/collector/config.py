from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class CollectorServiceSettings(BaseSettings):
    service_name: str = "collector"
    service_version: str = "0.1.0"
    
    telegram_api_id: int = Field(..., env="TELEGRAM_API_ID")
    telegram_api_hash: str = Field(..., env="TELEGRAM_API_HASH")
    telegram_phone: str = Field(..., env="TELEGRAM_PHONE")
    
    session_name: str = Field(default="collector_session", env="SESSION_NAME")
    channels_config_path: str = Field(
        default="/app/config/channels.yaml",
        env="CHANNELS_CONFIG_PATH"
    )
    
    search_api_url: str = Field(
        default="http://search-api:8000",
        env="SEARCH_API_URL"
    )
    
    history_limit: int = Field(default=1000, env="HISTORY_LIMIT")
    min_message_length: int = Field(default=50, env="MIN_MESSAGE_LENGTH")
    max_message_length: int = Field(default=10000, env="MAX_MESSAGE_LENGTH")
    skip_empty_messages: bool = Field(default=False, env="SKIP_EMPTY_MESSAGES")
    
    # Message filtering settings
    filter_media_only: bool = Field(
        default=True,
        env="FILTER_MEDIA_ONLY",
        description="Filter out messages with only media and no meaningful text"
    )
    filter_ads: bool = Field(
        default=True,
        env="FILTER_ADS",
        description="Filter out advertisement messages"
    )
    
    batch_size: int = Field(default=50, env="BATCH_SIZE")
    batch_timeout_seconds: int = Field(default=300, env="BATCH_TIMEOUT_SECONDS")
    
    collect_on_startup: bool = Field(default=True, env="COLLECT_ON_STARTUP")
    
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = '.env'
        case_sensitive = False


settings = CollectorServiceSettings()
