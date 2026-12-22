"""Application configuration with zero-egress sovereign mode enforcement."""

from typing import Literal
from urllib.parse import urlparse

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOCAL_HOSTS = {"localhost", "127.0.0.1", "vllm", "postgres", "langfuse"}


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Sovereign Clinical AI Safety & MLOps Gateway"
    app_env: str = "development"
    log_level: str = "INFO"

    # Zero-trust policy: prevents accidental outbound calls to third-party LLM APIs
    strict_sovereign_mode: bool = True

    # Phase 1 stateful retrieval & local embeddings
    database_url: str = "postgresql://clinical:clinical_dev_only@localhost:5432/clinical_rag"
    retrieval_backend: Literal["auto", "postgres", "memory"] = "auto"
    embedding_provider: Literal["auto", "fastembed", "hash"] = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_top_k: int = 2

    # Phase 1 self-hosted vLLM endpoint (Turing sm_75 / 8 GiB VRAM default)
    vllm_base_url: str = "http://localhost:8001/v1"
    vllm_model: str = "Qwen/Qwen2.5-3B-Instruct-AWQ"

    # Safety thresholds
    block_on_prompt_injection: bool = True
    redact_pii_before_inference: bool = True

    # Phase 2 observability (self-hosted Langfuse)
    langfuse_enabled: bool = False
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None

    @field_validator("vllm_base_url")
    @classmethod
    def validate_sovereign_endpoint(cls, value: str, info) -> str:
        """Ensure inference endpoints stay inside private/local boundaries in sovereign mode."""
        strict = info.data.get("strict_sovereign_mode", True)
        parsed = urlparse(value)
        if strict and parsed.hostname not in LOCAL_HOSTS:
            raise ValueError(
                f"External inference host '{parsed.hostname}' is blocked when "
                "STRICT_SOVEREIGN_MODE=true."
            )
        return value


def get_settings() -> Settings:
    """Return a validated Settings instance."""
    return Settings()
