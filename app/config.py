from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    chat_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen2.5:3b-instruct"
    chat_model_provider: str = "ollama"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimensions: int = 1024
    database_url: str
    max_distance: float = 0.4

    hf_token: str
    hf_hub_offline: bool = False
    disable_safetensors_conversion: bool = True

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", case_sensitive=False, extra="ignore"
    )


settings = Settings()
