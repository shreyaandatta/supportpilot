"""Load the fictional shop documents (tests/fixtures/*.md) into the database.

Run: .venv/bin/python scripts/seed_demo.py
Safe to repeat: a document with the same name is replaced.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT  # noqa: E402
from app.db import connect, init_schema, store_document  # noqa: E402
from app.ingest import ingest  # noqa: E402


def main() -> None:
    with connect() as conn:
        init_schema(conn)
        for path in sorted((ROOT / "tests" / "fixtures").glob("*.md")):
            chunks = ingest(path.name, path.read_bytes())
            store_document(conn, path.name, chunks)
            print(f"{path.name}: {len(chunks)} sections")


if __name__ == "__main__":
    main()
