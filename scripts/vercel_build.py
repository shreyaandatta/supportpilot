"""Vercel's build step: fetch the model, then bring the database up to date."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fetch_model  # noqa: E402

if __name__ == "__main__":
    fetch_model.main()
    if not os.environ.get("DATABASE_URL"):
        sys.exit("DATABASE_URL is not set. Connect a Postgres database to the project first.")

    from app.config import get_settings
    from app.db import connect
    from app.setup import prepare

    if not get_settings().admin_password:
        print("Warning: ADMIN_PASSWORD is unset or too short, so admin access will be off.")
    with connect() as conn:
        # A preview often shares the live database: it must not replace its vectors.
        prepare(conn, only_if_empty=os.environ.get("VERCEL_ENV") != "production")
    print("The database is ready.")
