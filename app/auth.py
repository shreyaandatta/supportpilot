"""The single admin account: password login, session cookie and CSRF token."""

import hmac
import secrets
from datetime import timedelta

from fastapi import HTTPException, Request, Response

from app.config import get_settings
from app.db import session
from app.limits import take

COOKIE = "supportpilot_admin"
CSRF_HEADER = "X-CSRF-Token"
LOGIN_ATTEMPTS = 5
LOGIN_WINDOW_SECONDS = 15 * 60
SITE_LOGIN_ATTEMPTS = 100  # all visitors together, against guessing from many addresses


def _sign(purpose: str, token: str) -> str:
    # Keyed with the password, so changing it ends every session.
    key = get_settings().admin_password.encode()
    return hmac.new(key, f"{purpose}:{token}".encode(), "sha256").hexdigest()


def _require_enabled() -> None:
    if not get_settings().admin_password:
        raise HTTPException(403, "Admin access is turned off.")


def _is_local(request: Request) -> bool:
    # A proxy may pass on its own idea of the host, so any sign of one means not local.
    proxied = get_settings().trusted_proxy_hops > 0 or "x-forwarded-for" in request.headers
    return not proxied and request.url.hostname in {"localhost", "127.0.0.1", "::1"}


def login(request: Request, response: Response, visitor: str, password: str) -> str:
    """Set the session cookie and return the CSRF token."""
    _require_enabled()
    # Counted before checking, so parallel guesses cannot slip through.
    take("login", visitor, per_window=LOGIN_ATTEMPTS, window_seconds=LOGIN_WINDOW_SECONDS)
    take("login", "site", per_window=SITE_LOGIN_ATTEMPTS, window_seconds=LOGIN_WINDOW_SECONDS)
    expected = get_settings().admin_password
    # Equal-length digests: compare_digest alone would leak the length.
    if not hmac.compare_digest(_sign("login", password), _sign("login", expected)):
        raise HTTPException(401, "Wrong password.")

    token = secrets.token_urlsafe(32)
    token += "." + _sign("cookie", token)  # lets a made-up cookie fail without the database
    lifetime = timedelta(hours=get_settings().session_hours)
    with session() as conn:
        conn.execute("DELETE FROM rate_limits WHERE scope = 'login' AND visitor = %s", (visitor,))
        conn.execute(
            "INSERT INTO admin_sessions (token_hash, expires_at) VALUES (%s, now() + %s)",
            (_sign("session", token), lifetime),
        )
    response.set_cookie(
        COOKIE,
        token,
        max_age=int(lifetime.total_seconds()),
        httponly=True,
        samesite="strict",
        secure=not _is_local(request),  # Safari drops Secure cookies on http://localhost
    )
    return _sign("csrf", token)


def current_csrf(request: Request) -> str | None:
    """The CSRF token of a valid session, or None if there is no valid session."""
    token = request.cookies.get(COOKIE)
    if not token or not get_settings().admin_password:
        return None
    value, _, signature = token.partition(".")
    if not hmac.compare_digest(signature.encode(), _sign("cookie", value).encode()):
        return None
    with session() as conn:
        found = conn.execute(
            "SELECT 1 FROM admin_sessions WHERE token_hash = %s AND expires_at > now()",
            (_sign("session", token),),
        ).fetchone()
    return _sign("csrf", token) if found else None


def require_admin(request: Request) -> None:
    """A dependency: 401 without a session, 403 for a change without its CSRF token."""
    _require_enabled()
    csrf = current_csrf(request)
    if csrf is None:
        raise HTTPException(401, "Please log in.")
    if request.method not in {"GET", "HEAD"}:
        sent = request.headers.get(CSRF_HEADER, "")
        if not hmac.compare_digest(sent.encode(), csrf.encode()):
            raise HTTPException(403, "Your session token is missing or stale. Reload the page.")


def logout(request: Request, response: Response) -> None:
    with session() as conn:
        conn.execute(
            "DELETE FROM admin_sessions WHERE token_hash = %s",
            (_sign("session", request.cookies.get(COOKIE, "")),),
        )
    response.delete_cookie(COOKIE, httponly=True, samesite="strict", secure=not _is_local(request))
