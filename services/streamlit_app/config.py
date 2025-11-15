from pydantic import Field
from pydantic_settings import BaseSettings


class StreamlitAppSettings(BaseSettings):
    service_name: str = "streamlit-app"
    service_version: str = "0.1.0"
    
    # Search API settings
    search_api_url: str = Field(
        default="http://search-api:8000",
        env="SEARCH_API_URL",
        description="URL of the search API service"
    )
    
    # App settings
    max_results: int = Field(
        default=10,
        env="MAX_RESULTS",
        ge=1,
        le=50,
        description="Maximum number of search results to display"
    )
    
    page_title: str = Field(
        default="T-Plexity Search",
        env="PAGE_TITLE",
        description="Streamlit page title"
    )
    
    page_icon: str = Field(
        default="🔍",
        env="PAGE_ICON",
        description="Streamlit page icon"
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


settings = StreamlitAppSettings()

