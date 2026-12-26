"""Shared fixtures. Unit tests are offline: a fake model server, no database, no .env."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator

# Set before the app is imported, so a developer's .env cannot change test results.
os.environ.update(RETRIEVAL_BACKEND="memory", EMBEDDING_PROVIDER="hash", GATEWAY_API_KEY="")
os.environ.pop("GATEWAY_API_KEY")

import httpx
import pytest
from fastapi.testclient import TestClient

from clinical_gateway.api import main
from clinical_gateway.config import get_settings
from clinical_gateway.inference.vllm_client import SovereignVLLMClient

SCREEN_CLEAR = {"addressed_to_software": False}


def is_screen(request: httpx.Request) -> bool:
    """True for the injection-screen call that precedes every triage call."""
    body = json.loads(request.content)
    return body["response_format"]["json_schema"]["name"] == "injection_screen"


def model_reply(content: str | dict, *, output_tokens: int = 50) -> httpx.Response:
    """An OpenAI-style chat response wrapping the given model output."""
    text = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}}],
            "usage": {"completion_tokens": output_tokens, "total_tokens": 500},
        },
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    get_settings.cache_clear()
    main.get_retrieval_runtime.cache_clear()
    with TestClient(main.app) as test_client:
        yield test_client
    get_settings.cache_clear()


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> Callable:
    """Install a fake vLLM server. Returns the list of request bodies it received."""

    def install(handler: Callable[[httpx.Request], httpx.Response]) -> list[dict]:
        seen: list[dict] = []

        def record(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content))
            return model_reply(SCREEN_CLEAR) if is_screen(request) else handler(request)

        fake = SovereignVLLMClient("http://vllm/v1", "m", transport=httpx.MockTransport(record))
        # Keep cache_clear: the app's shutdown hook calls it.
        stub = lambda: fake  # noqa: E731
        stub.cache_clear = lambda: None
        monkeypatch.setattr(main, "get_vllm_client", stub)
        return seen

    return install
