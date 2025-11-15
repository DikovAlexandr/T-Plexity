from pydantic import Field
from pydantic_settings import BaseSettings


class TelegramBotSettings(BaseSettings):
    service_name: str = "telegram-bot"
    service_version: str = "0.1.0"
    
    # Telegram Bot settings
    bot_token: str = Field(..., env="TELEGRAM_BOT_TOKEN", description="Telegram bot token from @BotFather")
    
    # Search API settings
    search_api_url: str = Field(
        default="http://search-api:8000",
        env="SEARCH_API_URL",
        description="URL of the search API service"
    )
    
    # Bot behavior settings
    max_results: int = Field(
        default=5,
        env="MAX_RESULTS",
        ge=1,
        le=20,
        description="Maximum number of search results to return"
    )
    
    enable_preview: bool = Field(
        default=True,
        env="ENABLE_PREVIEW",
        description="Enable link previews in messages"
    )
    
    enable_llm_answers: bool = Field(
        default=False,
        env="ENABLE_LLM_ANSWERS",
        description="Enable LLM-based answer generation (requires LLM_ENABLED=true in Search API)"
    )
    
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = '.env'
        case_sensitive = False


settings = TelegramBotSettings()

