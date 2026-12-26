"""Sovereign mode must cover every outbound destination."""

import pytest
from pydantic import ValidationError

from clinical_gateway.config import Settings, is_internal_host


def make(**overrides) -> Settings:
    return Settings(_env_file=None, **{"retrieval_backend": "postgres", **overrides})


@pytest.mark.parametrize(
    "overrides",
    [
        {"vllm_base_url": "https://api.openai.com/v1"},
        {"vllm_base_url": "http://localhost.evil.example/v1"},
        {"database_url": "postgresql://u:p@db.evil.example/x"},
        # libpq connects to the query-string host, whatever the URL seems to say.
        {"database_url": "postgresql://u:p@localhost/x?host=evil.example"},
        {"database_url": "postgresql://u:p@localhost,evil.example/x"},
    ],
)
def test_external_destination_is_refused(overrides: dict) -> None:
    with pytest.raises(ValidationError, match="STRICT_SOVEREIGN_MODE"):
        make(**overrides)


def test_external_destination_is_allowed_only_when_mode_is_off() -> None:
    cfg = make(vllm_base_url="https://llm.example/v1", strict_sovereign_mode=False)
    assert cfg.vllm_base_url == "https://llm.example/v1"


@pytest.mark.parametrize(
    ("host", "internal"),
    [
        ("localhost", True),
        ("vllm", True),
        ("127.0.0.1", True),
        ("10.0.0.5", True),
        ("8.8.8.8", False),
        ("169.254.169.254", False),  # Cloud metadata endpoint.
        ("0.0.0.0", False),  # noqa: S104
        (None, False),
    ],
)
def test_is_internal_host(host: str | None, internal: bool) -> None:
    assert is_internal_host(host) is internal
