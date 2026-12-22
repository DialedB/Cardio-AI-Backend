
"""Environment-backed application configuration."""

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local .env file."""

    app_name: str = Field(default="cardiosmart-backend", validation_alias="APP_NAME")
    app_env: Literal["local", "development", "test", "staging", "production"] = Field(
        default="local", validation_alias="APP_ENV"
    )
    debug: bool = Field(default=False, validation_alias="DEBUG")
    database_url: str = Field(
        default="postgresql+psycopg://cardiosmart:cardiosmart@localhost:5432/cardiosmart",
        validation_alias="DATABASE_URL",
    )
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    rag_implementation: str | None = Field(
        default=None, validation_alias="RAG_IMPLEMENTATION"
    )
    cors_origins: list[str] = Field(
        default_factory=list, validation_alias="CORS_ORIGINS"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def forbid_wildcard_cors_outside_local(self) -> Self:
        if self.app_env != "local" and "*" in self.cors_origins:
            raise ValueError("CORS_ORIGINS may not contain '*' unless APP_ENV is 'local'")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return one immutable-by-convention settings instance per process."""

    return Settings()
