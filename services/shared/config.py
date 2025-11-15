import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class SharedSettings(BaseSettings):
    environment: str = Field(default="development", env="ENVIRONMENT")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    embedding_service_url: str = Field(
        default="http://embedding-service:8001",
        env="EMBEDDING_SERVICE_URL"
    )
    search_service_url: str = Field(
        default="http://search-service:8000",
        env="SEARCH_SERVICE_URL"
    )
    
    redis_url: Optional[str] = Field(default=None, env="REDIS_URL")
    
    class Config:
        env_file = '.env'
        case_sensitive = False


def get_service_settings(service_name: str) -> SharedSettings:
    settings = SharedSettings()
    return settings

