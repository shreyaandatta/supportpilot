from types import SimpleNamespace

import psycopg
import pytest

from app import answer, db, limits, main, proof
from app.config import get_settings
from app.db import connect, init_schema

COUNTERS = (
    "rate_limits, gemini_usage, answer_cache, answers, admin_sessions, used_challenges, leases"
)
PASSWORD = "test-admin-password"


@pytest.fixture(autouse=True)
def no_real_services(monkeypatch):
    """Tests must not touch the real database or call Gemini by accident."""

    def refuse(*args, **kwargs):
        raise AssertionError("a test reached for a real service")

    monkeypatch.setattr(db, "get_pool", refuse)
    monkeypatch.setattr(answer, "get_llm", refuse)
    monkeypatch.setattr(main, "get_embedder", lambda: SimpleNamespace(warm_up=lambda: None))


@pytest.fixture
def env(monkeypatch):
    """Call with settings to override, e.g. env(QUESTIONS_PER_DAY=2)."""

    def clear():
        get_settings.cache_clear()
        limits._slots.cache_clear()
        proof._pressure.clear()

    def override(**values):
        for name, value in values.items():
            monkeypatch.setenv(name, str(value))
        clear()

    yield override
    monkeypatch.undo()
    clear()


def make_pdf(pages: list[str]) -> bytes:
    """A minimal PDF with one line of Helvetica text per input line (ASCII only)."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        lines = (
            line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
            for line in text.splitlines()
        )
        stream = "".join(
            f"BT /F1 11 Tf 40 {750 - 14 * n} Td ({line}) Tj ET\n" for n, line in enumerate(lines)
        )
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
            f" /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}endstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010} 00000 n \n" for offset in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


@pytest.fixture(scope="module")
def test_db():
    """An empty test database, or a skip saying why there is none."""
    settings = get_settings()
    url = settings.test_database_url
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    if url == settings.database_url:
        pytest.skip("TEST_DATABASE_URL must differ from DATABASE_URL: tests delete all documents")
    try:
        conn = connect(url)
    except psycopg.OperationalError:
        pytest.skip("cannot connect to TEST_DATABASE_URL")
    with conn:
        if not conn.execute(
            "SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"
        ).fetchone():
            pytest.skip("pgvector extension is not available on the test Postgres server")
        init_schema(conn)
        conn.execute("DELETE FROM documents")
        yield conn
        conn.execute("DELETE FROM documents")


@pytest.fixture(scope="module")
def test_pool(test_db):
    with db.make_pool(get_settings().test_database_url) as pool:
        yield pool


@pytest.fixture
def app_db(test_db, test_pool, env, monkeypatch):
    """Run the app on the test database, with empty counters and generous limits."""
    test_db.execute(f"TRUNCATE {COUNTERS}")
    monkeypatch.setattr(db, "get_pool", lambda: test_pool)
    env(
        ADMIN_PASSWORD=PASSWORD,
        TRUSTED_PROXY_HOPS=0,
        QUESTIONS_PER_MINUTE=1000,
        QUESTIONS_PER_DAY=1000,
        QUESTION_GAP_SECONDS=0,
        GEMINI_CALLS_PER_DAY=400,
        NETWORK_QUESTIONS_PER_MINUTE=1000,
        NETWORK_QUESTIONS_PER_DAY=1000,
        POW_MIN_BITS=0,
        POW_MAX_BITS=0,
    )
    yield test_db
    test_db.execute(f"TRUNCATE {COUNTERS}")
    test_db.execute("DELETE FROM documents")
