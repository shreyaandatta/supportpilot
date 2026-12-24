"""Load the fictional shop documents (tests/fixtures/*.md) into the database.

Run: .venv/bin/python scripts/seed_demo.py
Safe to repeat: a document with the same name is replaced.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db import connect  # noqa: E402
from app.setup import prepare, seed_demo  # noqa: E402

if __name__ == "__main__":
    with connect() as conn:
        prepare(conn)
        seed_demo(conn)
