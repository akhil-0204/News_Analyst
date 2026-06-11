from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "News Analyst"
    database_url: str = "sqlite:///./news_analyst.db"
    source_config_path: Path = Path("config/sources.yaml")
    briefing_storage_dir: Path = Path("data/briefings")
    news_api_key: str | None = None
    enable_scheduler: bool = True
    ingest_interval_minutes: int = 30
    daily_briefing_hour: int = 7
    embedding_dimensions: int = 64

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
