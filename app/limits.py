"""Usage limits. Counters live in Postgres, so restarts and extra workers share them."""

import hashlib
import hmac
import ipaddress
import logging
import math
import secrets
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, time, timedelta
from functools import lru_cache
from threading import Condition

from fastapi import Request

from app.config import get_settings
from app.db import session

log = logging.getLogger(__name__)

SLOT_WAIT_SECONDS = 3
GEMINI_WINDOW_SECONDS = 3600
HOUR_LIMIT = "This demo is very busy right now. Please try again later."
SITE_LIMIT = "This demo has reached its question limit for today. Please come back tomorrow."


class LimitExceeded(Exception):
    """The request was refused; the message is safe to show."""

    def __init__(self, message: str, retry_after: float, status: int = 429) -> None:
        super().__init__(message)
        self.retry_after = max(1, math.ceil(retry_after))
        self.status = status


# --- Who is asking ---


def _parse_ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    value = value.strip()
    if value.startswith("["):  # [v6]:port
        value = value[1:].split("]")[0]
    elif value.count(":") == 1:  # v4:port
        value = value.split(":")[0]
    try:
        return ipaddress.ip_address(value.split("%")[0])
    except ValueError:
        return None


def _peer_was_rewritten(request: Request, forwarded: str) -> bool:
    """Whether the peer came from X-Forwarded-For and not from the connection.

    Uvicorn sets port 0, which no real connection has, or the port in the header.
    Comparing the address alone would let a visitor name their own address to get
    out of their allowance.
    """
    if not request.client:
        return False
    host, port = request.client
    entries = {entry.strip() for entry in forwarded.split(",")}
    return port == 0 or f"{host}:{port}" in entries or f"[{host}]:{port}" in entries


def client_address(request: Request) -> str:
    """The visitor's address: the peer, or what a trusted proxy reported.

    Each trusted proxy appends the address it saw, so with N of them only the Nth
    entry from the right is reliable. Anything further left is typed by the visitor.
    """
    peer = request.client.host if request.client else ""
    forwarded = ",".join(request.headers.getlist("x-forwarded-for"))
    hops = get_settings().trusted_proxy_hops
    if hops > 0:
        entries = forwarded.split(",") if forwarded else []
        address = _parse_ip(entries[-hops]) if len(entries) >= hops else None
        address = address or _parse_ip(peer)
    elif forwarded and _peer_was_rewritten(request, forwarded):
        # Uvicorn itself rewrites the peer from this header for local connections.
        # We were not told to trust it, so all such visitors share one allowance.
        log.warning("X-Forwarded-For is in use but TRUSTED_PROXY_HOPS is 0")
        return "untrusted-forwarded"
    else:
        address = _parse_ip(peer)

    if address is None:
        return "unknown"
    if address.version == 6:
        if address.ipv4_mapped:
            return str(address.ipv4_mapped)
        # One customer usually gets a whole /64, so a single address means little.
        return str(ipaddress.ip_network((address, 64), strict=False))
    return str(address)


@lru_cache
def _hash_key() -> bytes:
    # IPv4 addresses are few enough to hash them all, so the hash needs a secret
    # that is not in the database. The API key is one that survives restarts.
    secret = get_settings().gemini_api_key.encode() or secrets.token_bytes(32)
    return hmac.digest(secret, b"supportpilot visitor hash", "sha256")


def visitor_id(request: Request) -> str:
    """A dependency: a stable id for the visitor that does not reveal the address."""
    return hmac.new(_hash_key(), client_address(request).encode(), hashlib.sha256).hexdigest()


# --- Per visitor ---


def _until_tomorrow(now: datetime) -> float:
    tomorrow = datetime.combine(now.date() + timedelta(days=1), time(), UTC)
    return (tomorrow - now).total_seconds()


def take(
    scope: str,
    visitor: str,
    *,
    per_window: int,
    window_seconds: float = 60,
    per_day: int | None = None,
    gap_seconds: float = 0,
) -> None:
    """Count one use, or raise LimitExceeded without counting it. Days are UTC."""
    with session() as conn, conn.transaction():
        # The upsert locks the row, so a burst from one visitor is checked one by
        # one. clock_timestamp() is read after the lock; now() would be too early.
        day, day_count, recent, now = conn.execute(
            "INSERT INTO rate_limits (scope, visitor) VALUES (%s, %s)"
            " ON CONFLICT (scope, visitor) DO UPDATE SET scope = EXCLUDED.scope"
            " RETURNING day, day_count, recent, clock_timestamp()",
            (scope, visitor),
        ).fetchone()
        now = now.astimezone(UTC)
        if day != now.date():
            day_count = 0
        if per_day is not None and day_count >= per_day:
            raise LimitExceeded(
                f"You have reached today's limit of {per_day}. Please come back tomorrow.",
                _until_tomorrow(now),
            )
        age = [(now - t).total_seconds() for t in recent]
        if age and age[-1] < gap_seconds:
            raise LimitExceeded(
                "You're going a little fast. Please wait a few seconds.", gap_seconds - age[-1]
            )
        used = sum(a < window_seconds for a in age)
        if used >= per_window:
            wait = window_seconds - age[-per_window] if per_window > 0 else window_seconds
            raise LimitExceeded("Too many requests. Please wait a moment and try again.", wait)
        conn.execute(
            "UPDATE rate_limits SET day = %s, day_count = %s, recent = %s"
            " WHERE scope = %s AND visitor = %s",
            (now.date(), day_count + 1, [*recent, now][-max(per_window, 1) :], scope, visitor),
        )


def take_question(visitor: str) -> None:
    s = get_settings()
    take(
        "chat",
        visitor,
        per_window=s.questions_per_minute,
        per_day=s.questions_per_day,
        gap_seconds=s.question_gap_seconds,
    )
    # Cached answers and refusals cost no Gemini call, but still CPU time and a row.
    with session() as conn:
        today = conn.execute(
            "SELECT count(*) FROM answers"
            " WHERE created_at >= date_trunc('day', now(), 'UTC')"
        ).fetchone()[0]
    if today >= s.site_questions_per_day:
        raise LimitExceeded(SITE_LIMIT, _until_tomorrow(datetime.now(UTC)))


# --- Whole site ---


def gemini_calls_today() -> int:
    with session() as conn:
        row = conn.execute(
            "SELECT calls FROM gemini_usage WHERE day = (now() AT TIME ZONE 'utc')::date"
        ).fetchone()
    return row[0] if row else 0


def check_gemini_budget() -> None:
    """Refuse early, before embedding. reserve_gemini_call is what enforces the cap."""
    if gemini_calls_today() >= get_settings().gemini_calls_per_day:
        raise LimitExceeded(SITE_LIMIT, _until_tomorrow(datetime.now(UTC)))


def reserve_gemini_call() -> None:
    """Count one request to Gemini, or raise LimitExceeded. Failed requests stay counted."""
    limit = get_settings().gemini_calls_per_day
    try:
        # So that a few visitors cannot use up the whole day at once.
        take(
            "gemini",
            "site",
            per_window=get_settings().gemini_calls_per_hour,
            window_seconds=GEMINI_WINDOW_SECONDS,
        )
    except LimitExceeded as e:
        raise LimitExceeded(HOUR_LIMIT, e.retry_after) from None
    with session() as conn:
        reserved = limit > 0 and conn.execute(
            "INSERT INTO gemini_usage (day, calls) VALUES ((now() AT TIME ZONE 'utc')::date, 1)"
            " ON CONFLICT (day) DO UPDATE SET calls = gemini_usage.calls + 1"
            " WHERE gemini_usage.calls < %s RETURNING calls",
            (limit,),
        ).fetchone()
    if not reserved:
        raise LimitExceeded(SITE_LIMIT, _until_tomorrow(datetime.now(UTC)))


class _Slots:
    def __init__(self, total: int) -> None:
        self.total = total
        self.per_visitor = max(1, total // 2)  # nobody can hold them all
        self.used: Counter[str] = Counter()
        self.changed = Condition()

    def free_for(self, visitor: str) -> bool:
        return self.used.total() < self.total and self.used[visitor] < self.per_visitor


@lru_cache
def _slots() -> _Slots:
    return _Slots(get_settings().max_concurrent_answers)


@contextmanager
def answer_slot(visitor: str) -> Iterator[None]:
    """Bound the questions being embedded and answered at once, in this process."""
    slots = _slots()
    with slots.changed:
        if not slots.changed.wait_for(lambda: slots.free_for(visitor), SLOT_WAIT_SECONDS):
            raise LimitExceeded(
                "The assistant is busy. Please try again in a moment.", 5, status=503
            )
        slots.used[visitor] += 1
    try:
        yield
    finally:
        with slots.changed:
            slots.used[visitor] -= 1
            slots.used += Counter()  # drop zero entries
            slots.changed.notify_all()
