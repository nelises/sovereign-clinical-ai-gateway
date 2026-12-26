"""Rank fusion, and the same retrieval contract on both stores."""

import os

import pytest

from clinical_gateway.retrieval.embeddings import DeterministicHashEmbedder
from clinical_gateway.retrieval.hybrid_store import (
    InMemoryHybridStore,
    PostgresHybridStore,
    reciprocal_rank_fusion,
)
from clinical_gateway.synthetic_data import build_synthetic_ehr_records, build_synthetic_protocols

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")


def test_rrf_prefers_the_document_both_searches_like() -> None:
    fused = reciprocal_rank_fusion(["B", "A", "C"], ["A", "C"], k=60)
    assert fused[0] == ("A", pytest.approx(1 / 62 + 1 / 61), 2, 1)
    assert [doc for doc, *_ in fused] == ["A", "C", "B"]


# The original bug existed only in the Postgres store, and only the in-memory store
# was tested. Running one contract against both prevents that gap from returning.
@pytest.fixture(
    params=[
        "memory",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(not TEST_DATABASE_URL, reason="TEST_DATABASE_URL not set"),
        ),
    ]
)
def store(request):
    embedder = DeterministicHashEmbedder()
    built = (
        InMemoryHybridStore(embedder)
        if request.param == "memory"
        else PostgresHybridStore(TEST_DATABASE_URL, embedder)
    )
    built.upsert_protocols(build_synthetic_protocols())
    return built


@pytest.mark.parametrize("record", build_synthetic_ehr_records(), ids=lambda r: r.encounter_id)
def test_full_note_ranks_the_right_protocol_first_in_both_searches(store, record) -> None:
    top = store.hybrid_search(record.clinical_note, top_k=2)[0]
    assert top.protocol.protocol_id == record.reference_protocol_id
    assert top.lexical_rank == 1, "keyword search contributed nothing"


def test_upsert_is_idempotent(store) -> None:
    store.upsert_protocols(build_synthetic_protocols())
    assert len(store.hybrid_search("fever", top_k=10)) == 3


@pytest.mark.parametrize("query", ["the and of", "'; DROP TABLE clinical_protocols; --", "a & | !"])
def test_odd_queries_are_safe(store, query: str) -> None:
    assert len(store.hybrid_search(query, top_k=3)) == 3
