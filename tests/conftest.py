import psycopg
import pytest

from app.config import get_settings
from app.db import connect, init_schema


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
