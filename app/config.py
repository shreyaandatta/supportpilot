"""Settings from the environment and .env (the environment wins)."""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values

MIN_PASSWORD_CHARS = 12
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

    # Admin pages. Shorter passwords than MIN_PASSWORD_CHARS count as unset.
    admin_password: str = field(repr=False)
    session_hours: int

    # How many reverse proxies in front of the app append to X-Forwarded-For.
    # 0 means the header is not trusted.
    trusted_proxy_hops: int

    # Per visitor, then for the whole site
    max_question_chars: int
    questions_per_minute: int
    questions_per_day: int
    question_gap_seconds: float
    site_questions_per_day: int  # cached answers and refusals included
    gemini_calls_per_hour: int
    gemini_calls_per_day: int
    max_concurrent_answers: int

    gemini_timeout_seconds: float
    max_output_tokens: int
    cache_hours: int
    log_days: int  # how long questions and answers are kept

    max_upload_mb: int
    max_pdf_pages: int
    max_document_chars: int
    max_chunks: int
    max_documents: int

    suggested_questions: tuple[str, ...]
    support_contact: str


@lru_cache
def get_settings() -> Settings:
    env = {**dotenv_values(ROOT / ".env"), **os.environ}

    def get(name: str, default: str = "") -> str:
        return (env.get(name) or "").strip() or default  # blank means unset

    password = get("ADMIN_PASSWORD")
    return Settings(
        gemini_api_key=get("GEMINI_API_KEY"),
        gemini_model=get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        database_url=get("DATABASE_URL"),
        test_database_url=get("TEST_DATABASE_URL"),
        embedding_model=get("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
        min_similarity=float(get("MIN_SIMILARITY", "0.74")),
        top_k=int(get("TOP_K", "6")),
        admin_password=password if len(password) >= MIN_PASSWORD_CHARS else "",
        session_hours=int(get("SESSION_HOURS", "12")),
        trusted_proxy_hops=int(get("TRUSTED_PROXY_HOPS", "0")),
        max_question_chars=int(get("MAX_QUESTION_CHARS", "500")),
        questions_per_minute=int(get("QUESTIONS_PER_MINUTE", "5")),
        questions_per_day=int(get("QUESTIONS_PER_DAY", "30")),
        question_gap_seconds=float(get("QUESTION_GAP_SECONDS", "3")),
        site_questions_per_day=int(get("SITE_QUESTIONS_PER_DAY", "2000")),
        gemini_calls_per_hour=int(get("GEMINI_CALLS_PER_HOUR", "100")),
        gemini_calls_per_day=int(get("GEMINI_CALLS_PER_DAY", "400")),
        max_concurrent_answers=int(get("MAX_CONCURRENT_ANSWERS", "4")),
        gemini_timeout_seconds=float(get("GEMINI_TIMEOUT_SECONDS", "20")),
        max_output_tokens=int(get("MAX_OUTPUT_TOKENS", "1024")),
        cache_hours=int(get("CACHE_HOURS", "24")),
        log_days=int(get("LOG_DAYS", "30")),
        max_upload_mb=int(get("MAX_UPLOAD_MB", "10")),
        max_pdf_pages=int(get("MAX_PDF_PAGES", "200")),
        max_document_chars=int(get("MAX_DOCUMENT_CHARS", "500000")),
        max_chunks=int(get("MAX_CHUNKS", "500")),
        max_documents=int(get("MAX_DOCUMENTS", "20")),
        suggested_questions=tuple(
            q.strip() for q in get("SUGGESTED_QUESTIONS").split("|") if q.strip()
        ),
        support_contact=get("SUPPORT_CONTACT"),
    )
