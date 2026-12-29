from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SIMULATOR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "SIMULATOR_GEMINI_API_KEY",
            "GEMINI_API_KEY",
        ),
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        validation_alias=AliasChoices(
            "SIMULATOR_GEMINI_MODEL",
            "GEMINI_MODEL",
        ),
    )

    rhaena_base_url: str = "http://127.0.0.1:8001"
    rhaena_chat_path: str = "/api/v1/chat"
    rhaena_timeout_seconds: float = Field(default=45.0, gt=0)

    max_turns: int = Field(default=10, ge=1, le=30)
    min_seconds_between_llm_calls: float = Field(default=4.5, ge=0)
    max_llm_retries: int = Field(default=3, ge=0, le=10)
    llm_timeout_seconds: float = Field(default=45.0, gt=0)
    shopper_temperature: float = Field(default=0.85, ge=0.0, le=2.0)
    analyst_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    output_dir: Path = Path("runs")
    personas_file: Path = Path("personas/default_personas.json")

    def require_api_key(self) -> str:
        if self.gemini_api_key is None:
            raise ValueError(
                "SIMULATOR_GEMINI_API_KEY is not set. Copy .env.example to .env "
                "and add your Gemini API key."
            )
        value = self.gemini_api_key.get_secret_value().strip()
        if not value or value == "your-gemini-api-key-here":
            raise ValueError(
                "SIMULATOR_GEMINI_API_KEY is missing or still set to the placeholder."
            )
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
