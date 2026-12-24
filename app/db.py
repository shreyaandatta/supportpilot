"""Schema and document storage."""

from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings
from app.embeddings import DIMENSIONS, Embedder, get_embedder

# No vector index: an exact scan has perfect recall and is fast enough for one
# business's docs. Add HNSW (vector_cosine_ops) if that stops being true.
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS documents (
    id bigserial PRIMARY KEY,
    name text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigserial PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position int NOT NULL,
    page int,
    heading text,
    text text NOT NULL,
    embedding vector({DIMENSIONS}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS
        (to_tsvector('simple', coalesce(heading, '') || ' ' || text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
"""


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int | None = None
    heading: str | None = None


def connect(url: str | None = None) -> psycopg.Connection:
    """Open an autocommit connection; the caller closes it (or uses `with`)."""
    conn = psycopg.connect(url or get_settings().database_url, autocommit=True)
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        pass  # extension not created yet; init_schema registers it
    except BaseException:
        conn.close()
        raise
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    """Create the extension and tables if missing. Safe to run at every start."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute(SCHEMA)


def store_document(
    conn: psycopg.Connection,
    name: str,
    chunks: Sequence[Chunk],
    embedder: Embedder | None = None,
) -> int:
    """Embed and store a document, replacing any with the same name. Returns its id."""

    def clean(value: str | None) -> str | None:
        # PDF text can contain NULs, which Postgres rejects.
        return value.replace("\x00", "") if value is not None else None

    chunks = [Chunk(clean(c.text), c.page, clean(c.heading)) for c in chunks]
    chunks = [c for c in chunks if c.text.strip()]
    if not chunks:
        raise ValueError("The document has no text to store.")

    # Embed before the transaction so a slow model holds no locks.
    vectors = (embedder or get_embedder()).embed_passages(
        [f"{c.heading}\n{c.text}" if c.heading else c.text for c in chunks]
    )
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE name = %s", (name,))
        cur.execute("INSERT INTO documents (name) VALUES (%s) RETURNING id", (name,))
        document_id = cur.fetchone()[0]
        cur.executemany(
            "INSERT INTO chunks (document_id, position, page, heading, text, embedding)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            [
                (document_id, i, c.page, c.heading, c.text, v)
                for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )
    return document_id
