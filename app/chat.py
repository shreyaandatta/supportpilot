"""One visitor question from start to finish: limits, cache, answer, log."""

import hashlib
import json
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from app.answer import SYSTEM, Turn, answer
from app.config import get_settings
from app.db import session
from app.limits import Visitor, answer_slot, gemini_calls_today, take_question


def _normalise(question: str) -> str:
    text = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    return text.rstrip(" ?!.") or text


def _cache_key(question: str, history: Sequence[Turn], revision: int) -> str:
    s = get_settings()
    # The history is part of the key: it changes what the question means.
    parts = [
        revision,
        [s.gemini_model, s.embedding_model, s.min_similarity, s.top_k, SYSTEM],
        _normalise(question),
        [[_normalise(turn.question), turn.answer] for turn in history],
    ]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _look_up(question: str, history: Sequence[Turn]) -> tuple[str, dict | None]:
    """The cache key for the documents as they are now, and the cached response."""
    with session() as conn:
        revision = conn.execute("SELECT docs_revision FROM app_state").fetchone()[0]
        key = _cache_key(question, history, revision)
        row = conn.execute(
            "SELECT response FROM answer_cache"
            " WHERE key = %s AND created_at > now() - make_interval(hours => %s)",
            (key, get_settings().cache_hours),
        ).fetchone()
    # Entries from before this field existed have none.
    return key, {"degraded": False, **row[0]} if row else None


def _store(key: str, response: dict) -> None:
    with session() as conn:
        # If the documents changed meanwhile, this key is never read again.
        conn.execute(
            "INSERT INTO answer_cache (key, response) VALUES (%s, %s)"
            " ON CONFLICT (key) DO UPDATE"
            " SET response = EXCLUDED.response, created_at = now()",
            (key, Jsonb(response)),
        )


def _previous_turns(answer_ids: Sequence[UUID]) -> list[Turn]:
    """Earlier turns as they were really answered. Unknown or purged ids are skipped."""
    if not answer_ids:
        return []
    with session() as conn:
        rows = conn.execute(
            "SELECT id, question, answer FROM answers WHERE id = ANY(%s)", (list(answer_ids),)
        ).fetchall()
    turns = {id: Turn(question, answer) for id, question, answer in rows}
    return [turns[id] for id in answer_ids if id in turns]


def ask(question: str, previous: Sequence[UUID], visitor: Visitor) -> dict:
    """Return {id, answer, known, degraded, sources}. Raises LimitExceeded or LLMError.

    previous holds the ids of this visitor's last answers, oldest first.
    """
    use_llm = take_question(visitor)
    history = _previous_turns(previous)
    _, response = _look_up(question, history)
    cached = response is not None
    if not cached:
        with answer_slot(visitor.id):
            # Someone may have asked the same thing while this request waited.
            key, response = _look_up(question, history)
            cached = response is not None
            if not cached:
                response = asdict(answer(question, history=history, use_llm=use_llm))
                if not response["degraded"]:  # the next visitor may get a real answer
                    _store(key, response)
    with session() as conn:
        answer_id = conn.execute(
            "INSERT INTO answers (question, answer, known, cached, degraded)"
            " VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (question, response["answer"], response["known"], cached, response["degraded"]),
        ).fetchone()[0]
    return {"id": str(answer_id), **response}


def save_feedback(answer_id: UUID, helpful: bool) -> bool:
    """Ids are random and only sent to the person who asked, so they act as permission."""
    with session() as conn:
        updated = conn.execute(
            "UPDATE answers SET helpful = %s WHERE id = %s", (helpful, answer_id)
        )
        return updated.rowcount > 0


def unanswered(limit: int) -> list[dict]:
    with session() as conn:
        rows = conn.execute(
            "SELECT max(question), count(*), max(created_at) FROM answers"
            " WHERE NOT known AND NOT degraded"
            " GROUP BY lower(question) ORDER BY max(created_at) DESC LIMIT %s",
            (limit,),
        ).fetchall()
    return [{"question": q, "count": n, "last_asked": at} for q, n, at in rows]


def usage(days: int = 14) -> dict:
    s = get_settings()
    with session() as conn:
        rows = conn.execute(
            """
            SELECT d::date, count(a.id), count(a.id) FILTER (WHERE NOT a.known AND NOT a.degraded),
                   count(a.id) FILTER (WHERE a.cached),
                   coalesce((SELECT calls FROM gemini_usage g WHERE g.day = d::date), 0)
            FROM generate_series(
                (now() AT TIME ZONE 'utc')::date - %s::int,
                (now() AT TIME ZONE 'utc')::date, interval '1 day') AS d
            LEFT JOIN answers a ON a.created_at >= d AT TIME ZONE 'utc'
                AND a.created_at < (d + interval '1 day') AT TIME ZONE 'utc'
            GROUP BY d ORDER BY d DESC
            """,
            (days - 1,),
        ).fetchall()
        up, down = conn.execute(
            "SELECT count(*) FILTER (WHERE helpful), count(*) FILTER (WHERE NOT helpful)"
            " FROM answers"
        ).fetchone()
        documents = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
    return {
        "gemini_calls_today": gemini_calls_today(),
        "gemini_calls_limit": s.gemini_calls_per_day,
        "documents": documents,
        "documents_limit": s.max_documents,
        "feedback": {"up": up, "down": down},
        "days": [
            {"day": day, "questions": n, "unanswered": u, "cached": c, "gemini_calls": g}
            for day, n, u, c, g in rows
        ],
    }


def purge(conn: psycopg.Connection) -> None:
    """Delete what is no longer needed."""
    s = get_settings()
    conn.execute(
        "DELETE FROM answers WHERE created_at < now() - make_interval(days => %s)", (s.log_days,)
    )
    conn.execute(
        "DELETE FROM answer_cache WHERE created_at < now() - make_interval(hours => %s)",
        (s.cache_hours,),
    )
    conn.execute("DELETE FROM rate_limits WHERE day < (now() AT TIME ZONE 'utc')::date - 1")
    conn.execute("DELETE FROM admin_sessions WHERE expires_at < now()")
    conn.execute("DELETE FROM used_challenges WHERE expires_at < now()")
