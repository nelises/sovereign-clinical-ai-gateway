"""CLI script to ingest synthetic clinical protocols into PostgreSQL + pgvector."""

from __future__ import annotations

from clinical_gateway.config import get_settings
from clinical_gateway.retrieval.embeddings import build_embedding_provider
from clinical_gateway.retrieval.hybrid_store import PostgresHybridStore
from clinical_gateway.synthetic_data import build_synthetic_protocols


def main() -> None:
    cfg = get_settings()
    embedder = build_embedding_provider(cfg.embedding_provider, cfg.embedding_model)
    store = PostgresHybridStore(cfg.database_url, embedder)
    count = store.upsert_protocols(build_synthetic_protocols())
    print(
        f"Ingested {count} synthetic clinical protocols into PostgreSQL+pgvector "
        f"using embedder '{embedder.model_name}'."
    )


if __name__ == "__main__":
    main()
