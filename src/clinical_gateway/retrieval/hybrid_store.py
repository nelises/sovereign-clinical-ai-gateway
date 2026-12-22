"""Hybrid clinical protocol store combining pgvector dense search + lexical search via RRF."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from clinical_gateway.retrieval.embeddings import EMBEDDING_DIM, EmbeddingProvider
from clinical_gateway.schemas import ClinicalProtocolDoc

TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RetrievedProtocol:
    """A clinical protocol returned by hybrid search with auditable fusion score."""

    protocol: ClinicalProtocolDoc
    rrf_score: float
    dense_rank: int | None
    lexical_rank: int | None


def protocol_to_index_text(doc: ClinicalProtocolDoc) -> str:
    """Flatten a clinical protocol document into searchable text for embedding & FTS."""
    parts = [
        doc.protocol_id,
        doc.title,
        doc.department,
        "Red flags: " + "; ".join(doc.red_flags),
        "Guidance: " + doc.triage_guidance,
        "Contraindications: " + "; ".join(doc.contraindications),
    ]
    return "\n".join(parts)


def reciprocal_rank_fusion(
    dense_ids: list[str],
    lexical_ids: list[str],
    *,
    k: int = 60,
) -> list[tuple[str, float, int | None, int | None]]:
    """Fuse dense and lexical ranked lists using Reciprocal Rank Fusion (RRF)."""
    dense_ranks = {doc_id: rank for rank, doc_id in enumerate(dense_ids, start=1)}
    lexical_ranks = {doc_id: rank for rank, doc_id in enumerate(lexical_ids, start=1)}
    all_ids = set(dense_ranks) | set(lexical_ranks)

    scored: list[tuple[str, float, int | None, int | None]] = []
    for doc_id in all_ids:
        d_rank = dense_ranks.get(doc_id)
        l_rank = lexical_ranks.get(doc_id)
        score = 0.0
        if d_rank is not None:
            score += 1.0 / (k + d_rank)
        if l_rank is not None:
            score += 1.0 / (k + l_rank)
        scored.append((doc_id, score, d_rank, l_rank))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


class InMemoryHybridStore:
    """In-memory hybrid store sharing exact RRF fusion semantics for unit tests and offline mode."""

    def __init__(self, embedder: EmbeddingProvider) -> None:
        self._embedder = embedder
        self._docs: dict[str, ClinicalProtocolDoc] = {}
        self._texts: dict[str, str] = {}
        self._vectors: dict[str, list[float]] = {}

    def upsert_protocols(self, protocols: list[ClinicalProtocolDoc]) -> int:
        texts = [protocol_to_index_text(p) for p in protocols]
        vectors = self._embedder.embed(texts)
        for doc, text, vec in zip(protocols, texts, vectors, strict=True):
            self._docs[doc.protocol_id] = doc
            self._texts[doc.protocol_id] = text
            self._vectors[doc.protocol_id] = vec
        return len(protocols)

    def hybrid_search(self, query: str, *, top_k: int = 3) -> list[RetrievedProtocol]:
        if not self._docs:
            return []

        q_vec = self._embedder.embed([query])[0]
        q_tokens = set(TOKEN_RE.findall(query.lower()))

        # Dense cosine ranking
        dense_scored: list[tuple[str, float]] = []
        for doc_id, vec in self._vectors.items():
            dot = sum(a * b for a, b in zip(q_vec, vec, strict=True))
            norm_a = math.sqrt(sum(a * a for a in q_vec)) or 1.0
            norm_b = math.sqrt(sum(b * b for b in vec)) or 1.0
            dense_scored.append((doc_id, dot / (norm_a * norm_b)))
        dense_scored.sort(key=lambda item: (-item[1], item[0]))
        dense_ids = [doc_id for doc_id, _ in dense_scored]

        # Lexical overlap ranking
        lex_scored: list[tuple[str, int]] = []
        for doc_id, text in self._texts.items():
            doc_tokens = set(TOKEN_RE.findall(text.lower()))
            overlap = len(q_tokens & doc_tokens)
            if overlap > 0:
                lex_scored.append((doc_id, overlap))
        lex_scored.sort(key=lambda item: (-item[1], item[0]))
        lexical_ids = [doc_id for doc_id, _ in lex_scored]

        fused = reciprocal_rank_fusion(dense_ids, lexical_ids)[:top_k]
        return [
            RetrievedProtocol(
                protocol=self._docs[doc_id],
                rrf_score=round(score, 6),
                dense_rank=d_rank,
                lexical_rank=l_rank,
            )
            for doc_id, score, d_rank, l_rank in fused
        ]


class PostgresHybridStore:
    """Production PostgreSQL + pgvector hybrid store (HNSW cosine + tsvector GIN + RRF)."""

    def __init__(self, database_url: str, embedder: EmbeddingProvider) -> None:
        self._database_url = database_url
        self._embedder = embedder

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self._database_url)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
        register_vector(conn)
        return conn

    def initialize_schema(self) -> None:
        """Create pgvector extension, clinical_protocols table, and hybrid indexes."""
        with self._connect() as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS clinical_protocols (
                    protocol_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    department TEXT NOT NULL,
                    red_flags JSONB NOT NULL,
                    triage_guidance TEXT NOT NULL,
                    contraindications JSONB NOT NULL,
                    search_text TEXT NOT NULL,
                    search_tsv TSVECTOR GENERATED ALWAYS AS (
                        to_tsvector('english', search_text)
                    ) STORED,
                    embedding VECTOR({EMBEDDING_DIM}) NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_protocols_tsv
                ON clinical_protocols USING GIN (search_tsv)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_protocols_embedding_hnsw
                ON clinical_protocols USING hnsw (embedding vector_cosine_ops)
                """
            )
            conn.commit()

    def upsert_protocols(self, protocols: list[ClinicalProtocolDoc]) -> int:
        """Embed and upsert synthetic clinical protocols into PostgreSQL."""
        import json

        self.initialize_schema()
        texts = [protocol_to_index_text(p) for p in protocols]
        vectors = self._embedder.embed(texts)

        with self._connect() as conn:
            for doc, text, vec in zip(protocols, texts, vectors, strict=True):
                conn.execute(
                    """
                    INSERT INTO clinical_protocols (
                        protocol_id, title, department, red_flags,
                        triage_guidance, contraindications, search_text, embedding
                    ) VALUES (%s, %s, %s, %s::jsonb, %s, %s::jsonb, %s, %s)
                    ON CONFLICT (protocol_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        department = EXCLUDED.department,
                        red_flags = EXCLUDED.red_flags,
                        triage_guidance = EXCLUDED.triage_guidance,
                        contraindications = EXCLUDED.contraindications,
                        search_text = EXCLUDED.search_text,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        doc.protocol_id,
                        doc.title,
                        doc.department,
                        json.dumps(doc.red_flags),
                        doc.triage_guidance,
                        json.dumps(doc.contraindications),
                        text,
                        vec,
                    ),
                )
            conn.commit()
        return len(protocols)

    def hybrid_search(self, query: str, *, top_k: int = 3) -> list[RetrievedProtocol]:
        """Run dense pgvector search + PostgreSQL full-text search and fuse with RRF."""
        q_vec = self._embedder.embed([query])[0]
        candidate_k = max(top_k * 3, 10)

        with self._connect() as conn:
            dense_rows = conn.execute(
                """
                SELECT protocol_id, title, department, red_flags,
                       triage_guidance, contraindications
                FROM clinical_protocols
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (q_vec, candidate_k),
            ).fetchall()

            lexical_rows = conn.execute(
                """
                SELECT protocol_id, title, department, red_flags,
                       triage_guidance, contraindications
                FROM clinical_protocols
                WHERE search_tsv @@ websearch_to_tsquery('english', %s)
                ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC
                LIMIT %s
                """,
                (query, query, candidate_k),
            ).fetchall()

        docs_by_id: dict[str, ClinicalProtocolDoc] = {}
        for row in (*dense_rows, *lexical_rows):
            pid = row[0]
            if pid not in docs_by_id:
                docs_by_id[pid] = ClinicalProtocolDoc(
                    protocol_id=row[0],
                    title=row[1],
                    department=row[2],
                    red_flags=list(row[3]),
                    triage_guidance=row[4],
                    contraindications=list(row[5]),
                )

        dense_ids = [row[0] for row in dense_rows]
        lexical_ids = [row[0] for row in lexical_rows]
        fused = reciprocal_rank_fusion(dense_ids, lexical_ids)[:top_k]

        return [
            RetrievedProtocol(
                protocol=docs_by_id[doc_id],
                rrf_score=round(score, 6),
                dense_rank=d_rank,
                lexical_rank=l_rank,
            )
            for doc_id, score, d_rank, l_rank in fused
            if doc_id in docs_by_id
        ]
