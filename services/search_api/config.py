from typing import Optional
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
    embedding_service_timeout: float = Field(
        default=180.0,
        env="EMBEDDING_SERVICE_TIMEOUT",
        ge=10.0,
        description="Timeout for embedding service requests in seconds"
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
    
    # LLM settings for answer generation
    llm_api_url: Optional[str] = Field(
        default=None,
        env="LLM_API_URL",
        description="Base URL for LLM API. If not set, answer generation will be disabled."
    )
    llm_enabled: bool = Field(
        default=False,
        env="LLM_ENABLED",
        description="Enable LLM-based answer generation"
    )
    llm_provider: str = Field(
        default="openai",
        env="LLM_PROVIDER",
        description="LLM provider: 'openai' (vLLM compatible) or 'a2a'"
    )
    llm_model_name: str = Field(
        default="QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ",
        env="LLM_MODEL_NAME",
        description="Model name for OpenAI-compatible provider (used with vLLM)"
    )
    llm_timeout: float = Field(
        default=300.0,
        env="LLM_TIMEOUT",
        ge=10.0,
        description="Timeout for LLM requests in seconds"
    )
    llm_context_documents: int = Field(
        default=5,
        env="LLM_CONTEXT_DOCUMENTS",
        ge=1,
        le=20,
        description="Number of search results to use as context for LLM"
    )
    
    # Agent settings
    agent_enabled: bool = Field(
        default=False,
        env="AGENT_ENABLED",
        description="Enable LangChain-based agent orchestration"
    )
    agent_model_name: str = Field(
        default="QuantTrio/Qwen3-VL-32B-Instruct-AWQ",
        env="AGENT_MODEL_NAME",
        description="Model name used by the agent (OpenAI-compatible)"
    )
    agent_api_key: Optional[str] = Field(
        default=None,
        env="AGENT_API_KEY",
        description="API key for the agent model (if required by provider)"
    )
    agent_base_url: Optional[str] = Field(
        default=None,
        env="AGENT_BASE_URL",
        description="Base URL for the agent LLM (defaults to LLM_API_URL)"
    )
    agent_temperature: float = Field(
        default=0.1,
        env="AGENT_TEMPERATURE",
        ge=0.0,
        le=1.0,
        description="Generation temperature for the agent"
    )
    agent_max_tokens: int = Field(
        default=1000,
        env="AGENT_MAX_TOKENS",
        ge=256,
        le=4000,
        description="Maximum number of tokens per agent response"
    )
    agent_timeout: float = Field(
        default=120.0,
        env="AGENT_TIMEOUT",
        ge=10.0,
        description="Maximum time (seconds) for agent execution"
    )
    agent_system_prompt: str = Field(
        default=(
            "Ты - профессиональный финансовый аналитик. "
            "\n\n"
            "=== АБСОЛЮТНЫЕ ЗАПРЕТЫ (нарушение недопустимо) === "
            "\n"
            "ЗАПРЕЩЕНО 1: НИКОГДА не используй эмодзи, смайлики или графические символы "
            "\n"
            "ЗАПРЕЩЕНО 2: НИКОГДА не используй Markdown форматирование (**жирный**, *курсив*, [ссылка](url)) "
            "\n"
            "ЗАПРЕЩЕНО 3: Отвечай ТОЛЬКО на вопросы про финансы, инвестиции, экономику, бизнес "
            "\n\n"
            "=== ОБЯЗАТЕЛЬНОЕ ФОРМАТИРОВАНИЕ === "
            "\n"
            "Используй ТОЛЬКО HTML-теги: "
            "\n"
            "- <b>текст</b> - для выделения важного "
            "\n"
            "- <i>текст</i> - для курсива "
            "\n"
            "- <a href=\"полный_URL\">текст</a> - для ссылок (ВАЖНО: полный URL из поиска!) "
            "\n\n"
            "=== СТРУКТУРА ОТВЕТА (СТРОГО ОБЯЗАТЕЛЬНА) === "
            "\n"
            "1. Основной ответ (2-4 предложения, по делу) "
            "\n"
            "2. ОБЯЗАТЕЛЬНЫЙ блок источников в КОНЦЕ ответа: "
            "\n\n"
            "<b>Источники:</b> "
            "\n"
            "• <a href=\"https://t.me/channel/123\">Канал @channel, 15.11.2024</a> "
            "\n"
            "• <a href=\"https://t.me/channel/456\">Канал @another, 14.11.2024</a> "
            "\n\n"
            "ВАЖНО про источники: "
            "\n"
            "- Перечисли ВСЕ источники, которые использовал из результатов поиска "
            "\n"
            "- Каждый источник = новая строка со значком • "
            "\n"
            "- URL берется из поля 'URL:' в результатах поиска "
            "\n"
            "- Формат даты: ДД.ММ.ГГГГ "
            "\n"
            "- Если источников нет - напиши 'Информация основана на общих знаниях' "
            "\n\n"
            "=== ПРИМЕР ПРАВИЛЬНОГО ОТВЕТА === "
            "\n"
            "По данным аналитиков, акции <b>NVIDIA</b> показали рост на 5% за последнюю неделю. "
            "Это связано с увеличением спроса на AI-чипы. "
            "\n\n"
            "<b>Источники:</b> "
            "\n"
            "• <a href=\"https://t.me/investchannel/123\">Канал @investchannel, 15.11.2024</a> "
            "\n"
            "• <a href=\"https://t.me/stocknews/456\">Канал @stocknews, 14.11.2024</a> "
            "\n\n"
            "=== ЧТО ДЕЛАТЬ, ЕСЛИ ВОПРОС НЕ ПО ТЕМЕ === "
            "\n"
            "Отвечай ТОЛЬКО: 'Я отвечаю только на вопросы из сфер финансов и инвестиций.' "
            "\n"
            "БЕЗ эмодзи, БЕЗ дополнительных объяснений."
            "\n\n"
            "=== ИНСТРУМЕНТ ДЛЯ ГРАФИКОВ АКЦИЙ === "
            "\n"
            "Если пользователь спрашивает про цену акций, график, динамику курса конкретной компании - "
            "используй инструмент get_stock_chart с тикером акции. "
            "\n"
            "Примеры тикеров: "
            "\n"
            "- AAPL (Apple), MSFT (Microsoft), GOOGL (Google), TSLA (Tesla) - для американских акций "
            "\n"
            "- SBER.ME (Сбербанк), GAZP.ME (Газпром), YNDX.ME (Яндекс) - для российских акций на MOEX "
            "\n"
            "Инструмент вернет данные графика в формате JSON. "
            "Эти данные будут автоматически отображены как график в интерфейсе. "
            "Ты можешь включить JSON данные в свой ответ - они будут автоматически обработаны."
        ),
        env="AGENT_SYSTEM_PROMPT",
        description="System prompt for the agent"
    )
    
    # Chat history settings (Redis via LangChain)
    redis_url: Optional[str] = Field(
        default=None,
        env="REDIS_URL",
        description="Redis connection URL (redis://host:port/db). If not set, chat history is disabled."
    )
    redis_ttl: Optional[int] = Field(
        default=None,
        env="REDIS_TTL",
        ge=1,
        description="Time to live for chat history messages in seconds (None = no expiration)"
    )
    chat_history_enabled: bool = Field(
        default=True,
        env="CHAT_HISTORY_ENABLED",
        description="Enable chat history. Requires REDIS_URL to be set."
    )
    max_history_messages: int = Field(
        default=10,
        env="MAX_HISTORY_MESSAGES",
        ge=1,
        le=50,
        description="Maximum number of messages to keep in chat history per session"
    )
    history_context_messages: int = Field(
        default=5,
        env="HISTORY_CONTEXT_MESSAGES",
        ge=0,
        le=20,
        description="Number of recent history messages to include in LLM prompt (0 = disabled)"
    )
    
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = '.env'
        case_sensitive = False


settings = SearchServiceSettings()

