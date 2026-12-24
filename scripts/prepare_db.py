"""Bring the database up to date: tables, vectors of the current model, demo documents.

Run: .venv/bin/python scripts/prepare_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db import connect  # noqa: E402
from app.setup import prepare  # noqa: E402

if __name__ == "__main__":
    with connect() as conn:
        prepare(conn)
    print("The database is ready.")
