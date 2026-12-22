"""Tests for Phase 1 hybrid dense+lexical RRF retrieval and vLLM fallback synthesis."""

from fastapi.testclient import TestClient

from clinical_gateway.api.main import app
from clinical_gateway.inference.vllm_client import build_rag_prompt, synthesize_deterministic_rag
from clinical_gateway.retrieval.embeddings import DeterministicHashEmbedder
from clinical_gateway.retrieval.hybrid_store import InMemoryHybridStore, reciprocal_rank_fusion
from clinical_gateway.schemas import TriageAcuity
from clinical_gateway.synthetic_data import build_synthetic_ehr_records, build_synthetic_protocols

client = TestClient(app)


def test_reciprocal_rank_fusion_promotes_consensus_document() -> None:
    fused = reciprocal_rank_fusion(
        dense_ids=["DOC-B", "DOC-A", "DOC-C"],
        lexical_ids=["DOC-A", "DOC-C"],
        k=60,
    )
    # DOC-A appears at rank 2 (dense) and rank 1 (lexical) -> highest combined RRF score
    assert fused[0][0] == "DOC-A"
    assert fused[0][2] == 2
    assert fused[0][3] == 1


def test_in_memory_hybrid_store_ranks_matching_clinical_protocols_first() -> None:
    store = InMemoryHybridStore(DeterministicHashEmbedder())
    store.upsert_protocols(build_synthetic_protocols())

    cardiac_hits = store.hybrid_search("substernal chest pain and diaphoresis", top_k=2)
    assert cardiac_hits[0].protocol.protocol_id == "PROTO-CARD-001"
    assert cardiac_hits[0].rrf_score > 0

    sepsis_hits = store.hybrid_search("high fever shaking rigors tachycardia", top_k=2)
    assert sepsis_hits[0].protocol.protocol_id == "PROTO-SEPSIS-002"


def test_rag_prompt_and_deterministic_fallback_preserve_citations() -> None:
    store = InMemoryHybridStore(DeterministicHashEmbedder())
    store.upsert_protocols(build_synthetic_protocols())
    ehr = build_synthetic_ehr_records()[1]

    hits = store.hybrid_search(ehr.clinical_note, top_k=2)
    prompt = build_rag_prompt(ehr.clinical_note, hits)
    assert "PROTO-SEPSIS-002" in prompt

    result = synthesize_deterministic_rag(ehr.clinical_note, hits, include_citations=True)
    assert result.acuity_estimate == TriageAcuity.URGENT
    assert "PROTO-SEPSIS-002" in result.citations


def test_protocol_search_endpoint_returns_rrf_evidence() -> None:
    resp = client.get("/v1/protocols/search", params={"q": "chest pain diaphoresis", "top_k": 2})
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) >= 1
    assert items[0]["protocol_id"] == "PROTO-CARD-001"
    assert items[0]["rrf_score"] > 0
