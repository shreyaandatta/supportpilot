"""Proof of work: a small sum the browser must do before it may ask or log in.

Nobody notices one, but thousands of requests get expensive, whatever the number of
IP addresses. The sums get harder while the site is busy or under attack.
"""

import hashlib
import hmac
import secrets
import time
from threading import Lock
from typing import Literal

from pydantic import BaseModel, Field

from app import limits
from app.config import get_settings
from app.db import session

Purpose = Literal["chat", "login"]

LIFETIME_SECONDS = 300
PRESSURE_SECONDS = 5  # how long one reading is reused, so challenges cost no database work
BUSY_QUESTIONS_PER_MINUTE = 40
BUSY_LOGIN_FAILURES = 50  # within the login window
# The difficulty may rise while a browser works, but nobody can stock up on easy ones.
TOLERANCE_BITS = 2


class PowError(Exception):
    """The proof is missing or no good; a new challenge will do. Safe to show."""


class Proof(BaseModel):
    challenge: str = Field(max_length=200)
    nonce: str = Field(max_length=32)


_pressure: dict[str, tuple[float, float]] = {}  # purpose: (when read, value)
_pressure_lock = Lock()


def _read_pressure(purpose: Purpose) -> float:
    s = get_settings()
    if purpose == "login":
        return limits.login_failures() / BUSY_LOGIN_FAILURES
    with session() as conn:
        minute, today, hour_calls, day_calls = conn.execute(
            """
            SELECT (SELECT count(*) FROM answers WHERE created_at > now() - interval '1 minute'),
                   (SELECT count(*) FROM answers
                    WHERE created_at >= date_trunc('day', now(), 'UTC')),
                   (SELECT count(*) FROM rate_limits r, unnest(r.recent) AS used
                    WHERE r.scope = 'gemini' AND used > now() - interval '1 hour'),
                   coalesce((SELECT calls FROM gemini_usage
                             WHERE day = (now() AT TIME ZONE 'utc')::date), 0)
            """
        ).fetchone()
    return max(
        minute / BUSY_QUESTIONS_PER_MINUTE,
        today / max(s.site_questions_per_day, 1),
        hour_calls / max(s.gemini_calls_per_hour, 1),
        day_calls / max(s.gemini_calls_per_day, 1),
    )


def difficulty(purpose: Purpose) -> int:
    """Leading zero bits asked for now: the minimum until the site gets busy."""
    s = get_settings()
    now = time.monotonic()
    with _pressure_lock:
        read_at, pressure = _pressure.get(purpose, (float("-inf"), 0.0))
        if now - read_at > PRESSURE_SECONDS:
            pressure = min(_read_pressure(purpose), 1.0)
            _pressure[purpose] = (now, pressure)
    return s.pow_min_bits + round((s.pow_max_bits - s.pow_min_bits) * pressure**2)


def _sign(body: str) -> str:
    return hmac.new(limits.secret_key("proof of work"), body.encode(), "sha256").hexdigest()[:32]


def new_challenge(purpose: Purpose) -> dict:
    bits = difficulty(purpose)
    expires = int(time.time()) + LIFETIME_SECONDS
    body = f"{purpose}.{bits}.{expires}.{secrets.token_hex(16)}"
    return {"challenge": f"{body}.{_sign(body)}", "difficulty": bits}


def leading_zero_bits(digest: bytes) -> int:
    return len(digest) * 8 - int.from_bytes(digest).bit_length()


def check(purpose: Purpose, proof: Proof | None) -> None:
    """Accept a proof once, or raise PowError."""
    if proof is None:
        raise PowError("Your browser did not complete the security check. Reload the page.")
    body, _, signature = proof.challenge.rpartition(".")
    if not hmac.compare_digest(signature.encode(), _sign(body).encode()):
        raise PowError("The security check was not valid. Please try again.")
    # The signature holds, so these fields are our own.
    made_for, bits, expires, challenge_id = body.split(".")
    if made_for != purpose or int(expires) < time.time():
        raise PowError("The security check has expired. Please try again.")
    digest = hashlib.sha256(f"{proof.challenge}:{proof.nonce}".encode()).digest()
    if leading_zero_bits(digest) < int(bits):
        raise PowError("The security check was not completed. Please try again.")
    if int(bits) < difficulty(purpose) - TOLERANCE_BITS:
        raise PowError("The site is busy and needs a new security check. Please try again.")
    with session() as conn:
        fresh = conn.execute(
            "INSERT INTO used_challenges (id, expires_at) VALUES (%s, to_timestamp(%s))"
            " ON CONFLICT DO NOTHING",
            (challenge_id, int(expires)),
        ).rowcount
    if not fresh:
        raise PowError("The security check was already used. Please try again.")
