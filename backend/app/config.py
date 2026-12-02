from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]

class Settings(BaseSettings):

    APP_NAME: str = "Research AI"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"

    API_V1_PREFIX: str = "/api/v1"

    LOG_LEVEL: str = "INFO"

    OPENAI_API_KEY: str = ""
    TAVILY_API_KEY: str = ""

    DATABASE_URL: str = ""
    REDIS_URL: str = ""
    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
