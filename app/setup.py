"""Bring a database in line with this version of the app. Runs at deploy time."""

import logging

import psycopg

from app.config import ROOT
from app.db import documents_changed, init_schema, passage_text, store_document
from app.embeddings import get_embedder, model_version
from app.ingest import ingest

log = logging.getLogger(__name__)

DEMO_DOCS = ROOT / "tests" / "fixtures"  # a fictional shop


def _state(conn: psycopg.Connection) -> tuple[str | None, bool, int]:
    return conn.execute(
        "SELECT embedding_model, demo_seeded, (SELECT count(*) FROM documents) FROM app_state"
    ).fetchone()


def warn_if_outdated(conn: psycopg.Connection) -> None:
    model, _, documents = _state(conn)
    if documents and model != model_version():
        log.error("The documents were embedded by another model. Run scripts/prepare_db.py")


def seed_demo(conn: psycopg.Connection) -> None:
    """Store the sample shop's documents, replacing any with the same names."""
    for path in sorted(DEMO_DOCS.glob("*.md")):
        chunks = ingest(path.name, path.read_bytes())
        store_document(conn, path.name, chunks)
        print(f"Stored {path.name}: {len(chunks)} sections")


def _embed_again(conn: psycopg.Connection) -> None:
    """Vectors of two models cannot be compared, so replace them all at once."""
    while True:
        revision = conn.execute("SELECT docs_revision FROM app_state").fetchone()[0]
        rows = conn.execute("SELECT id, heading, text FROM chunks ORDER BY id").fetchall()
        vectors = get_embedder().embed_passages([passage_text(h, t) for _, h, t in rows])
        with conn.transaction(), conn.cursor() as cur:
            conn.execute("SET LOCAL statement_timeout = 0")
            documents_changed(conn)  # also locks out other changes
            now = conn.execute("SELECT docs_revision FROM app_state").fetchone()[0]
            if now == revision + 1:
                cur.executemany(
                    "UPDATE chunks SET embedding = %s WHERE id = %s",
                    [(vector, row[0]) for vector, row in zip(vectors, rows, strict=True)],
                )
                conn.execute("UPDATE app_state SET embedding_model = %s", (model_version(),))
                print(f"Embedded {len(rows)} sections with {model_version()}")
                return
        # Documents changed while we were embedding: start over.


def prepare(conn: psycopg.Connection, *, only_if_empty: bool = False) -> None:
    """Create the tables, embed again after a model change and, once per database,
    add the demo documents. Safe to repeat."""
    init_schema(conn)
    model, seeded, documents = _state(conn)
    if documents and only_if_empty:
        return
    if model != model_version():
        _embed_again(conn)
    # Only once: documents that the admin deleted must not come back.
    if not seeded:
        if not documents:
            seed_demo(conn)
        conn.execute("UPDATE app_state SET demo_seeded = true")
