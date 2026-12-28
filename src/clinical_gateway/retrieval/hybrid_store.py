"""Hybrid clinical protocol store combining pgvector dense search + lexical search via RRF."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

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
    """PostgreSQL store: pgvector cosine search plus full-text search, fused with RRF."""

    def __init__(self, database_url: str, embedder: EmbeddingProvider) -> None:
        self._database_url = database_url
        self._embedder = embedder

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self._database_url, connect_timeout=5)
        register_vector(conn)
        return conn

    def initialize_schema(self) -> None:
        """Create the extension, table and indexes. Runs at startup, never per query."""
        with psycopg.connect(self._database_url, connect_timeout=5) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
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
                "CREATE INDEX IF NOT EXISTS idx_protocols_tsv "
                "ON clinical_protocols USING GIN (search_tsv)"
            )
            # With a handful of rows Postgres scans the table and ignores this index.
            # It is here so behaviour does not change as the protocol library grows.
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_protocols_embedding_hnsw "
                "ON clinical_protocols USING hnsw (embedding vector_cosine_ops)"
            )

    def upsert_protocols(self, protocols: list[ClinicalProtocolDoc]) -> int:
        """Embed and insert protocols, replacing any with the same ID."""
        self.initialize_schema()
        texts = [protocol_to_index_text(p) for p in protocols]
        vectors = self._embedder.embed(texts)
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO clinical_protocols (
                    protocol_id, title, department, red_flags,
                    triage_guidance, contraindications, search_text, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (protocol_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    department = EXCLUDED.department,
                    red_flags = EXCLUDED.red_flags,
                    triage_guidance = EXCLUDED.triage_guidance,
                    contraindications = EXCLUDED.contraindications,
                    search_text = EXCLUDED.search_text,
                    embedding = EXCLUDED.embedding
                """,
                [
                    (
                        doc.protocol_id,
                        doc.title,
                        doc.department,
                        Jsonb(doc.red_flags),
                        doc.triage_guidance,
                        Jsonb(doc.contraindications),
                        text,
                        vec,
                    )
                    for doc, text, vec in zip(protocols, texts, vectors, strict=True)
                ],
            )
        return len(protocols)

    def hybrid_search(self, query: str, *, top_k: int = 3) -> list[RetrievedProtocol]:
        """Rank by meaning and by shared words, then fuse the two rankings."""
        q_vec = self._embedder.embed([query])[0]
        candidate_k = max(top_k * 3, 10)
        columns = "protocol_id, title, department, red_flags, triage_guidance, contraindications"

        with self._connect() as conn:
            dense_rows = conn.execute(
                f"SELECT {columns} FROM clinical_protocols "  # noqa: S608 - constant columns
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (q_vec, candidate_k),
            ).fetchall()

            # The words are joined with OR. websearch_to_tsquery joins them with AND, so
            # a whole patient note only matched a protocol containing every word of it,
            # and this half of the search returned nothing for most real notes.
            lexical_rows = conn.execute(
                f"""
                WITH q AS (
                    SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS terms
                    FROM unnest(to_tsvector('english', %s))
                )
                SELECT {columns} FROM clinical_protocols, q
                WHERE search_tsv @@ q.terms
                ORDER BY ts_rank_cd(search_tsv, q.terms) DESC, protocol_id
                LIMIT %s
                """,  # noqa: S608 - constant columns, values are bound parameters
                (query, candidate_k),
            ).fetchall()

        docs_by_id = {
            row[0]: ClinicalProtocolDoc(
                protocol_id=row[0],
                title=row[1],
                department=row[2],
                red_flags=row[3],
                triage_guidance=row[4],
                contraindications=row[5],
            )
            for row in (*dense_rows, *lexical_rows)
        }
        fused = reciprocal_rank_fusion([r[0] for r in dense_rows], [r[0] for r in lexical_rows])
        return [
            RetrievedProtocol(
                protocol=docs_by_id[doc_id],
                rrf_score=round(score, 6),
                dense_rank=d_rank,
                lexical_rank=l_rank,
            )
            for doc_id, score, d_rank, l_rank in fused[:top_k]
        ]
