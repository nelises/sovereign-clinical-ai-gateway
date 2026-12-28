"""Application configuration, including the no-external-hosts ("sovereign mode") policy."""

from __future__ import annotations

import ipaddress
from functools import lru_cache
from typing import Literal, Self
from urllib.parse import urlparse

from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Service names on the Compose network, plus loopback.
INTERNAL_HOSTNAMES = frozenset({"localhost", "vllm", "postgres"})


def is_internal_host(host: str | None) -> bool:
    """True for loopback, private-range IPs, and known Compose service names.

    Link-local addresses are private by RFC but are refused here, because
    169.254.169.254 is the cloud metadata endpoint.
    """
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host.lower() in INTERNAL_HOSTNAMES
    return (address.is_loopback or address.is_private) and not (
        address.is_link_local or address.is_unspecified
    )


def database_hosts(database_url: str) -> list[str]:
    """Return every host libpq would try.

    Parsed with libpq's own rules, not urlparse: a URL such as
    postgresql://localhost/db?host=evil.example really connects to evil.example.
    """
    info = conninfo_to_dict(database_url)
    raw = [str(info[key]) for key in ("host", "hostaddr") if info.get(key)]
    return [host for value in raw for host in value.split(",")]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Sovereign Clinical AI Gateway"
    log_level: str = "INFO"

    # Refuse to start if any configured service is outside the local boundary.
    strict_sovereign_mode: bool = True

    # When set, callers must send it as X-API-Key. Unset is for local development.
    gateway_api_key: SecretStr | None = None

    database_url: str = "postgresql://clinical:clinical_dev_only@localhost:5433/clinical_rag"
    retrieval_backend: Literal["auto", "postgres", "memory"] = "auto"
    embedding_provider: Literal["auto", "fastembed", "hash"] = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_top_k: int = 2

    vllm_base_url: str = "http://localhost:8001/v1"
    vllm_model: str = "Qwen/Qwen2.5-3B-Instruct-AWQ"
    vllm_timeout_s: float = 45.0

    block_on_prompt_injection: bool = True
    redact_pii_before_inference: bool = True

    @model_validator(mode="after")
    def enforce_internal_hosts(self) -> Self:
        """Check every outbound destination, not only the LLM."""
        if not self.strict_sovereign_mode:
            return self
        destinations = {"VLLM_BASE_URL": [urlparse(self.vllm_base_url).hostname]}
        if self.retrieval_backend != "memory":
            destinations["DATABASE_URL"] = database_hosts(self.database_url) or [None]
        for name, hosts in destinations.items():
            for host in hosts:
                if not is_internal_host(host):
                    raise ValueError(
                        f"{name} host '{host}' is not internal, which is blocked when "
                        "STRICT_SOVEREIGN_MODE=true."
                    )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the validated settings, read once per process."""
    return Settings()
