"""The single admin account: password login, session cookie and CSRF token."""

import hmac
import secrets
from datetime import timedelta

from fastapi import HTTPException, Request, Response

from app.config import get_settings
from app.db import session
from app.limits import LOGIN_WINDOW_SECONDS, Visitor, note_login_failure, take
from app.proof import Proof, check

COOKIE = "supportpilot_admin"
CSRF_HEADER = "X-CSRF-Token"
LOGIN_ATTEMPTS = 5
NETWORK_LOGIN_ATTEMPTS = 20
# There is no limit for all visitors together: attackers could reach it on purpose and
# lock the admin out. Their failures make the proof of work harder instead.
DEVICE_COOKIE = "supportpilot_device"
DEVICE_DAYS = 180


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
    proxied = proxied or get_settings().on_vercel
    return not proxied and request.url.hostname in {"localhost", "127.0.0.1", "::1"}


def _known_device(request: Request) -> str | None:
    """The id of a browser that has logged in before, from its signed cookie."""
    value, _, signature = request.cookies.get(DEVICE_COOKIE, "").partition(".")
    if value and hmac.compare_digest(signature.encode(), _sign("device", value).encode()):
        return _sign("device id", value)
    return None


def _count_attempt(request: Request, visitor: Visitor) -> tuple[str, str]:
    """Count one attempt, or raise LimitExceeded. Returns the scope and name used.

    A known device has its own allowance, so guesses from the same address or
    network do not use up the admin's. The cookie does not replace the password.
    """
    window = {"window_seconds": LOGIN_WINDOW_SECONDS}
    if device := _known_device(request):
        take("login-device", device, per_window=LOGIN_ATTEMPTS, **window)
        return "login-device", device
    take("login", visitor.id, per_window=LOGIN_ATTEMPTS, **window)
    take("login-network", visitor.network, per_window=NETWORK_LOGIN_ATTEMPTS, **window)
    return "login", visitor.id


def login(
    request: Request, response: Response, visitor: Visitor, password: str, proof: Proof | None
) -> str:
    """Set the session cookie and return the CSRF token."""
    _require_enabled()
    check("login", proof)
    # Counted before checking the password, so parallel guesses cannot slip through.
    counted = _count_attempt(request, visitor)
    expected = get_settings().admin_password
    # Equal-length digests: compare_digest alone would leak the length.
    if not hmac.compare_digest(_sign("login", password), _sign("login", expected)):
        note_login_failure()
        raise HTTPException(401, "Wrong password.")

    token = secrets.token_urlsafe(32)
    token += "." + _sign("cookie", token)  # lets a made-up cookie fail without the database
    lifetime = timedelta(hours=get_settings().session_hours)
    with session() as conn:
        conn.execute("DELETE FROM rate_limits WHERE scope = %s AND visitor = %s", counted)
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
    # Kept after logging out. Signed with the password, so changing it ends it.
    device = secrets.token_urlsafe(32)
    response.set_cookie(
        DEVICE_COOKIE,
        f"{device}.{_sign('device', device)}",
        max_age=DEVICE_DAYS * 24 * 3600,
        path="/api/admin/login",
        httponly=True,
        samesite="strict",
        secure=not _is_local(request),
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
