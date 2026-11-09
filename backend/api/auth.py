"""Fail-closed authentication and authorization for the Sigmo V2 API.

Two independent principal classes exist:

* Physical ingestion / maintenance automation uses scoped ``X-API-Key``
  credentials. These keys are server/device credentials, never human-user
  identity.
* Every protected human-user route uses a validated Supabase Bearer session
  plus the caller's database-backed ``public.user_roles`` row.

The browser dashboard key is intentionally NOT consulted for human-user
routes. A browser-visible identifier can therefore grant neither read access
nor mutation authority. Admin routes keep the server-held admin key as an
additional machine-to-machine gate, but the key alone is never sufficient:
a valid Supabase user and allowed DB role are also required.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable, Final

from fastapi import Request
from starlette.responses import JSONResponse, Response

from . import invitations as invitations_api

logger = logging.getLogger("sigmo.auth")

_ALLOWED_SCOPES: Final[frozenset[str]] = frozenset(
    {"device", "dashboard", "admin"}
)
_ALLOWED_USER_ROLES: Final[frozenset[str]] = frozenset(
    {"admin", "technician"}
)
_HEADER: Final[str] = "X-API-Key"

# Digest -> scope. Raw key material is never retained after configuration.
_KEY_SCOPES: dict[bytes, str] = {}

RoleResolver = Callable[[str], Awaitable[str | None]]
_ROLE_RESOLVER: RoleResolver | None = None


@dataclass(frozen=True)
class UserPrincipal:
    """Authoritative request identity after Supabase + DB-role validation."""

    user_id: str
    role: str
    email: str | None = None


@dataclass(frozen=True)
class RouteRule:
    method: str
    prefix: str
    api_scopes: frozenset[str] | None = None
    user_roles: frozenset[str] | None = None
    exact: bool = False


HUMAN_ROLES = frozenset({"admin", "technician"})
ADMIN_ONLY = frozenset({"admin"})
ADMIN_KEY = frozenset({"admin"})

# Most-specific rules MUST appear first. ``None`` means that credential class
# is not a gate for the route. Open routes have no matching rule.
_RULES: Final[tuple[RouteRule, ...]] = (
    # Physical/server operations. Supabase user identity is not the device
    # identity boundary; device hardening is handled by checklist section 4.
    RouteRule("POST", "/api/v2/telemetry", frozenset({"device", "admin"}), None, True),
    RouteRule("POST", "/api/v2/maintenance/", ADMIN_KEY, None),

    # Admin asset/config routes require BOTH server-held Admin key and a
    # validated human session. Asset reads remain available to Technicians;
    # the Vercel proxy applies the financial-field filter for that role.
    RouteRule("GET", "/api/v2/admin/motor-assets", ADMIN_KEY, HUMAN_ROLES, True),
    RouteRule("PUT", "/api/v2/admin/motor-assets/", ADMIN_KEY, ADMIN_ONLY),
    RouteRule("DELETE", "/api/v2/admin/motor-assets/", ADMIN_KEY, ADMIN_ONLY),
    RouteRule("GET", "/api/v2/admin/plant-config", ADMIN_KEY, ADMIN_ONLY, True),
    RouteRule("PUT", "/api/v2/admin/plant-config/", ADMIN_KEY, ADMIN_ONLY),
    # Fail closed for future /admin additions until a narrower rule is added.
    RouteRule("GET", "/api/v2/admin/", ADMIN_KEY, ADMIN_ONLY),
    RouteRule("POST", "/api/v2/admin/", ADMIN_KEY, ADMIN_ONLY),
    RouteRule("PUT", "/api/v2/admin/", ADMIN_KEY, ADMIN_ONLY),
    RouteRule("PATCH", "/api/v2/admin/", ADMIN_KEY, ADMIN_ONLY),
    RouteRule("DELETE", "/api/v2/admin/", ADMIN_KEY, ADMIN_ONLY),

    # Executive financial/decision data is Admin-only.
    RouteRule("GET", "/api/v2/views/executive", None, ADMIN_ONLY, True),

    # Invitations are human Admin operations. No browser API key is needed or
    # trusted; the handler uses the already-validated request principal.
    RouteRule("POST", "/api/v2/invitations", None, ADMIN_ONLY, True),

    # Protected signed-in user surfaces.
    RouteRule("GET", "/api/v2/motors", None, HUMAN_ROLES),
    RouteRule("GET", "/api/v2/faults", None, HUMAN_ROLES),
    RouteRule("GET", "/api/v2/alerts", None, HUMAN_ROLES),
    RouteRule("POST", "/api/v2/alerts/", None, HUMAN_ROLES),
    RouteRule("DELETE", "/api/v2/alerts/", None, HUMAN_ROLES),
    RouteRule("POST", "/api/v2/ai/", None, HUMAN_ROLES),
    RouteRule("GET", "/api/v2/views/", None, HUMAN_ROLES),
)


def _digest(raw_key: str) -> bytes:
    return hashlib.sha256(raw_key.encode("utf-8")).digest()


def _config_error(index: int, reason: str) -> ValueError:
    # Do not include raw entries: malformed values are secrets too.
    return ValueError(f"SIGMO_API_KEYS entry #{index} invalid: {reason}")


def load_keys(raw: str) -> int:
    """Parse ``key:scope,key2:scope`` into the in-process digest store.

    Parsing is transactional: malformed replacement config leaves the last
    known-good store untouched. The empty string clears the store so every
    API-key-protected route fails closed with 503.
    """
    parsed: dict[bytes, str] = {}
    seen_raw: list[str] = []
    entries = [entry.strip() for entry in (raw or "").split(",") if entry.strip()]
    for index, entry in enumerate(entries, start=1):
        if entry.count(":") != 1:
            raise _config_error(index, "expected exactly one ':' separator")
        key, scope = (part.strip() for part in entry.rsplit(":", 1))
        scope = scope.lower()
        if not key:
            raise _config_error(index, "key is empty")
        if not scope or scope not in _ALLOWED_SCOPES:
            raise _config_error(index, "scope is missing or unsupported")
        if any(hmac.compare_digest(key, prior) for prior in seen_raw):
            raise _config_error(index, "key is duplicated")
        seen_raw.append(key)
        parsed[_digest(key)] = scope

    _KEY_SCOPES.clear()
    _KEY_SCOPES.update(parsed)
    return len(parsed)


def reset_keys() -> None:
    """Test-only cleanup helper; production loads once during lifespan."""
    _KEY_SCOPES.clear()


def configure_role_resolver(resolver: RoleResolver | None) -> None:
    """Bind the DB role resolver without importing the repository here."""
    global _ROLE_RESOLVER
    _ROLE_RESOLVER = resolver


def _scope_for(raw_key: str) -> str | None:
    candidate = _digest(raw_key)
    matched: str | None = None
    # Check every digest. No early exit based on attacker-controlled input.
    for digest, scope in _KEY_SCOPES.items():
        if hmac.compare_digest(candidate, digest):
            matched = scope
    return matched


def _rule_for(method: str, path: str) -> RouteRule | None:
    method = method.upper()
    for rule in _RULES:
        if method != rule.method:
            continue
        if rule.exact and path == rule.prefix:
            return rule
        if not rule.exact and path.startswith(rule.prefix):
            return rule
    return None


def _error(status: int, code: str, message: str, *, bearer: bool = False) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if bearer and status == 401 else None
    return JSONResponse(
        status_code=status,
        content={"detail": {"code": code, "message": message}},
        headers=headers,
    )


def _bearer_token(request: Request) -> str:
    raw = request.headers.get("Authorization", "").strip()
    scheme, separator, token = raw.partition(" ")
    if not separator or scheme.lower() != "bearer" or not token.strip():
        return ""
    return token.strip()


async def _validate_user(request: Request, allowed_roles: frozenset[str]) -> Response | None:
    token = _bearer_token(request)
    if not token:
        return _error(
            401,
            "missing_session",
            "A valid signed-in session is required.",
            bearer=True,
        )

    try:
        invitations_api.ensure_configured()
        user = await invitations_api.introspect_token(token)
    except invitations_api.InvalidSession:
        return _error(
            401,
            "invalid_session",
            "The session is invalid or expired. Sign in again.",
            bearer=True,
        )
    except invitations_api.InviteError as exc:
        # Auth-provider outage/configuration failure must fail closed, never
        # degrade to accepting a key or unverified JWT claims.
        status = exc.status if exc.status >= 500 else 503
        return _error(
            status,
            "session_validation_unavailable",
            "Session validation is temporarily unavailable.",
        )

    user_id = str(user.get("id") or "").strip()
    if not user_id:
        return _error(401, "invalid_session", "Invalid session identity.", bearer=True)
    if _ROLE_RESOLVER is None:
        logger.error("DB role resolver is not configured")
        return _error(503, "role_validation_unavailable", "Role validation is unavailable.")

    try:
        role = await _ROLE_RESOLVER(user_id)
    except Exception as exc:
        logger.error("DB role lookup failed for validated user %s: %s", user_id, exc)
        return _error(503, "role_validation_unavailable", "Role validation is unavailable.")

    role = str(role or "").strip().lower()
    if role not in _ALLOWED_USER_ROLES or role not in allowed_roles:
        return _error(403, "forbidden", "The signed-in user is not authorized for this action.")

    email_raw = user.get("email")
    principal = UserPrincipal(
        user_id=user_id,
        role=role,
        email=str(email_raw).strip() if email_raw else None,
    )
    request.state.user_principal = principal
    return None


async def enforce_api_key(request: Request, call_next) -> Response:
    """Enforce the current route's machine and/or human authorization gates."""
    rule = _rule_for(request.method, request.url.path)
    if rule is None:
        return await call_next(request)

    if rule.api_scopes is not None:
        if not _KEY_SCOPES:
            return _error(
                503,
                "api_auth_not_configured",
                "API authentication is not configured.",
            )
        supplied = request.headers.get(_HEADER, "")
        scope = _scope_for(supplied) if supplied else None
        if scope is None:
            return _error(401, "invalid_api_key", "Missing or invalid API key.")
        if scope not in rule.api_scopes:
            return _error(403, "insufficient_scope", "API key scope is not permitted.")

    if rule.user_roles is not None:
        denied = await _validate_user(request, rule.user_roles)
        if denied is not None:
            return denied

    return await call_next(request)


def require_principal(request: Request) -> UserPrincipal:
    """Return the middleware-validated principal or fail closed in handlers."""
    principal = getattr(request.state, "user_principal", None)
    if not isinstance(principal, UserPrincipal):
        raise RuntimeError("Validated user principal is missing from request state")
    return principal
