import sys
from pydantic import Field
from pydantic_settings import BaseSettings


class TelegramBotSettings(BaseSettings):
    service_name: str = "telegram-bot"
    service_version: str = "0.1.0"
    
    # Telegram Bot settings
    # TODO: move Telegram bot token to env file, I'm don't know why it's not working with .env file
    bot_token: str = Field(
        default="8458362196:AAHuM87XCXcO1GfvYsxKVT7rYl_G6gplNlI",
        env="TELEGRAM_BOT_TOKEN",
        description="Telegram bot token from @BotFather"
    )
    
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
        case_sensitive = False


try:
    settings = TelegramBotSettings()
except Exception as e:
    if "bot_token" in str(e).lower() or "TELEGRAM_BOT_TOKEN" in str(e):
        print(
            "ОШИБКА: Не установлена переменная окружения TELEGRAM_BOT_TOKEN\n"
            "Пожалуйста, установите токен Telegram бота:\n"
            "  export TELEGRAM_BOT_TOKEN='ваш_токен_от_BotFather'\n"
            "или добавьте его в файл .env:\n"
            "  TELEGRAM_BOT_TOKEN=ваш_токен_от_BotFather\n"
            "\n"
            "Для получения токена:\n"
            "  1. Откройте Telegram и найдите @BotFather\n"
            "  2. Отправьте команду /newbot\n"
            "  3. Следуйте инструкциям для создания бота\n"
            "  4. Скопируйте полученный токен\n",
            file=sys.stderr
        )
    raise

