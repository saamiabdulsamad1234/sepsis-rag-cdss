from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    openai_api_key: str = ""
    model_name: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"
    top_k: int = 4
    api_key: str = ""        # required by the HTTP API (X-API-Key)
    app_password: str = ""   # required by the Streamlit app for AI features
    max_ai_calls_per_day: int = 100


@lru_cache
def get_settings() -> Settings:
    return Settings()
