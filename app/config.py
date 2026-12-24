"""Settings from the environment and .env (the environment wins)."""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(repr=False)  # keep the key out of logs
    gemini_model: str
    database_url: str
    test_database_url: str
    embedding_model: str
    min_similarity: float
    top_k: int


@lru_cache
def get_settings() -> Settings:
    env = {**dotenv_values(ROOT / ".env"), **os.environ}

    def get(name: str, default: str = "") -> str:
        return (env.get(name) or "").strip() or default  # blank means unset

    return Settings(
        gemini_api_key=get("GEMINI_API_KEY"),
        gemini_model=get("GEMINI_MODEL", "gemini-3.8-flash"),
        database_url=get("DATABASE_URL"),
        test_database_url=get("TEST_DATABASE_URL"),
        embedding_model=get("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
        min_similarity=float(get("MIN_SIMILARITY", "0.74")),
        top_k=int(get("TOP_K", "6")),
    )
