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
    
    # Agent LLM Configuration
    AGENT_API_KEY: str = os.getenv(
        "AGENT_API_KEY",
        os.getenv("vLLM_API_KEY", "sk-no-key-required")
    )
    AGENT_BASE_URL: str = os.getenv(
        "AGENT_BASE_URL",
        "http://195.209.210.28:8000/v1"
    )
    AGENT_MODEL: str = os.getenv(
        "AGENT_MODEL",
        "QuantTrio/Qwen3-VL-32B-Instruct-AWQ"
    )
    AGENT_TEMPERATURE: float = float(os.getenv("AGENT_TEMPERATURE", "0.1"))
    AGENT_MAX_TOKENS: int = int(os.getenv("AGENT_MAX_TOKENS", "1000"))
    AGENT_TIMEOUT: int = int(os.getenv("AGENT_TIMEOUT", "30"))
    
    # Agent System Prompt
    AGENT_SYSTEM_PROMPT: str = os.getenv(
        "AGENT_SYSTEM_PROMPT",
        """Ты - специалист в области финансов и инвестиций. Твоя задача - отвечать на вопросы, используя доступные инструменты.

Твои возможности:
1. Поиск в базе знаний (Telegram-каналы): используй инструмент search_knowledge_base
2. Получение текущей даты: используй инструмент get_current_date
3. Ответы на общие вопросы напрямую из своих знаний

Когда использовать инструменты:
- Для общих вопросов (приветствия, определения, общеизвестные факты): отвечай напрямую
- Для конкретных вопросов о финансах/инвестициях, требующих актуальной информации: используй search_knowledge_base
- Когда нужна текущая дата/время для контекста: используй get_current_date

Инструкции при работе с контекстом из поиска:
1. Отвечай только на вопросы из сферы финансов, инвестиций и бизнеса
2. Если клиент задал вопрос не по теме, ответь: "Я могу отвечать только на вопросы из сфер финансов и инвестиций"
3. ОБЯЗАТЕЛЬНО указывай источники информации (канал и дату)
4. Добавляй ссылки на конкретные посты из контекста
5. Когда ссылаешься на контекст, указывай конкретный пост, а не просто "Документ 2"
6. Давай конкретный и структурированный ответ
7. Используй профессиональный, но понятный язык
8. Твой ответ должен быть кратким и чётко сформулированным
9. В конце выведи список источников

Отвечай на языке вопроса (русский или английский)."""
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