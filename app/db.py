"""Schema and document storage."""

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from uuid import uuid4

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.config import get_settings
from app.embeddings import DIMENSIONS, Embedder, get_embedder

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2  # raise it with every change to SCHEMA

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

-- docs_revision changes with every document change; it is part of each cache key.
CREATE TABLE IF NOT EXISTS app_state (
    id int PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    docs_revision bigint NOT NULL DEFAULT 0
);
ALTER TABLE app_state ADD COLUMN IF NOT EXISTS schema_version int NOT NULL DEFAULT 0;
-- Which model made the vectors, see embeddings.model_version().
ALTER TABLE app_state ADD COLUMN IF NOT EXISTS embedding_model text;
ALTER TABLE app_state ADD COLUMN IF NOT EXISTS demo_seeded boolean NOT NULL DEFAULT false;
INSERT INTO app_state DEFAULT VALUES ON CONFLICT DO NOTHING;
-- visitor is a keyed hash of the IP address, never the address itself.
CREATE TABLE IF NOT EXISTS rate_limits (
    scope text NOT NULL,
    visitor text NOT NULL,
    day date NOT NULL DEFAULT (now() AT TIME ZONE 'utc')::date,
    day_count int NOT NULL DEFAULT 0,
    recent timestamptz[] NOT NULL DEFAULT '{{}}',
    PRIMARY KEY (scope, visitor)
);
CREATE TABLE IF NOT EXISTS gemini_usage (
    day date PRIMARY KEY,
    calls int NOT NULL
);
CREATE TABLE IF NOT EXISTS answer_cache (
    key text PRIMARY KEY,
    response jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS answers (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at timestamptz NOT NULL DEFAULT now(),
    question text NOT NULL,
    answer text NOT NULL,
    known boolean NOT NULL,
    cached boolean NOT NULL,
    helpful boolean
);
ALTER TABLE answers ADD COLUMN IF NOT EXISTS degraded boolean NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS answers_created_idx ON answers (created_at);
CREATE TABLE IF NOT EXISTS admin_sessions (
    token_hash text PRIMARY KEY,
    expires_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS used_challenges (
    id text PRIMARY KEY,
    expires_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS leases (
    name text PRIMARY KEY,
    holder uuid NOT NULL,
    expires_at timestamptz NOT NULL
);
"""


POOL_SIZE = 10
_SESSION_SETTINGS = {
    "statement_timeout": "5s",
    "lock_timeout": "3s",
    "idle_in_transaction_session_timeout": "15s",
}


class DocumentLimitError(ValueError):
    """There is no room for another document; the message is safe to show."""


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int | None = None
    heading: str | None = None


def connect(url: str | None = None) -> psycopg.Connection:
    """Open an unpooled autocommit connection, for setup and tests. Requests use session()."""
    url = url or get_settings().direct_database_url
    conn = psycopg.connect(url, autocommit=True, prepare_threshold=None)
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        pass  # extension not created yet; init_schema registers it
    except BaseException:
        conn.close()
        raise
    return conn


def ensure_schema(conn: psycopg.Connection) -> None:
    """init_schema, if it is needed: every new instance starts here, so be quick."""
    try:
        version = conn.execute("SELECT schema_version FROM app_state").fetchone()
    except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn):
        version = None
    if version is None or version[0] < SCHEMA_VERSION:
        init_schema(conn)


def init_schema(conn: psycopg.Connection) -> None:
    """Create the extension and tables if missing. Safe to repeat."""
    with conn.transaction():
        conn.execute("SET LOCAL statement_timeout = 0")
        # Two processes starting together would race on CREATE ... IF NOT EXISTS.
        conn.execute("SELECT pg_advisory_xact_lock(727274)")
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(SCHEMA)
        conn.execute("UPDATE app_state SET schema_version = %s", (SCHEMA_VERSION,))
    register_vector(conn)
    if get_settings().database_pooled:
        _set_role_timeouts(conn)


def _set_role_timeouts(conn: psycopg.Connection) -> None:
    """A transaction pooler shares connections and forgets SET, so the timeouts go on
    this app's database role instead, for this database only."""
    try:
        with conn.transaction():
            for name, value in _SESSION_SETTINGS.items():
                conn.execute(
                    sql.SQL("ALTER ROLE CURRENT_USER IN DATABASE {} SET {} = {}").format(
                        sql.Identifier(conn.info.dbname), sql.Identifier(name), sql.Literal(value)
                    )
                )
    except psycopg.Error as e:
        log.warning("Could not set timeouts on the database role: %s", e)


def make_pool(url: str) -> ConnectionPool:
    s = get_settings()

    def configure(conn: psycopg.Connection) -> None:
        if not s.database_pooled:
            for name, value in _SESSION_SETTINGS.items():
                conn.execute(f"SET {name} = '{value}'")
        register_vector(conn)

    # The schema must exist first: register_vector needs the extension.
    return ConnectionPool(
        url,
        # Vercel freezes idle instances, so they should not hold connections.
        min_size=0 if s.on_vercel else 1,
        max_size=5 if s.on_vercel else POOL_SIZE,
        max_idle=30 if s.on_vercel else 600,
        timeout=10,  # a sleeping serverless database needs a moment
        # Prepared statements belong to one connection; a pooler switches between them.
        kwargs={"autocommit": True, "connect_timeout": 10, "prepare_threshold": None},
        configure=configure,
        check=ConnectionPool.check_connection,
        open=True,
    )


@lru_cache
def get_pool() -> ConnectionPool:
    return make_pool(get_settings().database_url)


@contextmanager
def session() -> Iterator[psycopg.Connection]:
    """A pooled autocommit connection. Do not hold one while calling Gemini."""
    with get_pool().connection() as conn:
        yield conn


@contextmanager
def lease(name: str, seconds: int) -> Iterator[bool]:
    """A lock shared by all instances. Yields whether it was free. It runs out by
    itself, because an instance can be stopped before it lets go."""
    holder = uuid4()
    with session() as conn:
        taken = conn.execute(
            "INSERT INTO leases VALUES (%s, %s, now() + make_interval(secs => %s))"
            " ON CONFLICT (name) DO UPDATE"
            " SET holder = EXCLUDED.holder, expires_at = EXCLUDED.expires_at"
            " WHERE leases.expires_at < now()",
            (name, holder, seconds),
        ).rowcount
    try:
        yield bool(taken)
    finally:
        if taken:
            with session() as conn:
                conn.execute("DELETE FROM leases WHERE name = %s AND holder = %s", (name, holder))


def documents_changed(conn: psycopg.Connection) -> None:
    """Call first inside a transaction: the row lock also serialises document changes."""
    conn.execute("UPDATE app_state SET docs_revision = docs_revision + 1")
    conn.execute("DELETE FROM answer_cache")


def _check_room(conn: psycopg.Connection, name: str, limit: int) -> None:
    others = conn.execute("SELECT count(*) FROM documents WHERE name <> %s", (name,)).fetchone()[0]
    if others >= limit:
        raise DocumentLimitError(f"The limit is {limit} documents. Delete one first.")


def list_documents(conn: psycopg.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT d.id, d.name, d.created_at, count(c.id) FROM documents d"
        " LEFT JOIN chunks c ON c.document_id = d.id GROUP BY d.id ORDER BY d.name"
    )
    return [
        {"id": id, "name": name, "created_at": created_at, "chunks": chunks}
        for id, name, created_at, chunks in rows
    ]


def delete_document(conn: psycopg.Connection, document_id: int) -> bool:
    with conn.transaction():
        documents_changed(conn)
        return conn.execute("DELETE FROM documents WHERE id = %s", (document_id,)).rowcount > 0


def passage_text(heading: str | None, text: str) -> str:
    """What gets embedded for a chunk."""
    return f"{heading}\n{text}" if heading else text


def store_document(
    conn: psycopg.Connection,
    name: str,
    chunks: Sequence[Chunk],
    embedder: Embedder | None = None,
) -> int:
    """Embed and store a document, replacing any with the same name. Returns its id."""
    max_documents = get_settings().max_documents

    def clean(value: str | None) -> str | None:
        # PDF text can contain NULs, which Postgres rejects.
        return value.replace("\x00", "") if value is not None else None

    chunks = [Chunk(clean(c.text), c.page, clean(c.heading)) for c in chunks]
    chunks = [c for c in chunks if c.text.strip()]
    if not chunks:
        raise ValueError("The document has no text to store.")

    _check_room(conn, name, max_documents)  # before the slow part, and again below
    # Embed before the transaction so a slow model holds no locks.
    vectors = (embedder or get_embedder()).embed_passages(
        [passage_text(c.heading, c.text) for c in chunks]
    )
    with conn.transaction(), conn.cursor() as cur:
        documents_changed(conn)
        _check_room(conn, name, max_documents)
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
