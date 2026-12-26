"""Local CPU embedding providers (ONNX FastEmbed for runtime, deterministic hash for CI)."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Protocol

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(Protocol):
    """Protocol for local zero-egress embedding generators."""

    @property
    def dim(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class DeterministicHashEmbedder:
    """Zero-download, deterministic 384-d bag-of-tokens embedder for offline CI and fallback."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "deterministic-hash-384"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            tokens = TOKEN_RE.findall(text.lower())
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self._dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FastEmbedProvider:
    """CPU-pinned ONNX Runtime embedder (default: BAAI/bge-small-en-v1.5, 384 dims).

    Pinned to CPU so the 8 GiB RTX 2080 Super stays dedicated to quantized vLLM serving.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self._model_name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self._dim = EMBEDDING_DIM

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = [vec.tolist() for vec in self._model.embed(texts)]
        if any(len(vec) != self._dim for vec in vectors):
            raise ValueError(f"{self._model_name} does not produce {self._dim}-d vectors")
        return vectors


def build_embedding_provider(
    provider: str = "auto",
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> EmbeddingProvider:
    """Select ONNX FastEmbed when requested/installed, else fall back to deterministic hash."""
    if provider == "hash":
        return DeterministicHashEmbedder()
    if provider in ("fastembed", "auto"):
        try:
            return FastEmbedProvider(model_name=model_name)
        except Exception as exc:
            if provider == "fastembed":
                raise
            # Hash vectors carry no meaning, so say so instead of degrading quietly.
            logger.warning("FastEmbed unavailable (%s); using hash embeddings", type(exc).__name__)
    return DeterministicHashEmbedder()
