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

# Digest -> machine principal. Raw key material is never retained after
# configuration. Device credentials may carry an exact server-side binding to
# one physical ``device_id`` / ``motor_id`` pair (SIGMO_RULES.md Section 15).
_KEY_PRINCIPALS: dict[bytes, "MachinePrincipal"] = {}

RoleResolver = Callable[[str], Awaitable[str | None]]
_ROLE_RESOLVER: RoleResolver | None = None


@dataclass(frozen=True)
class UserPrincipal:
    """Authoritative request identity after Supabase + DB-role validation."""

    user_id: str
    role: str
    email: str | None = None


@dataclass(frozen=True)
class MachinePrincipal:
    """Server-validated API-key identity.

    A ``device`` principal is operationally authorized only when both binding
    fields are present and exactly match the telemetry payload. Scope-only
    legacy device entries remain parseable so deployment starts cleanly, but
    telemetry using them is rejected fail-closed as ``device_binding_required``.
    Raw API-key material is never stored in this object.
    """

    scope: str
    device_id: str | None = None
    motor_id: str | None = None

    @property
    def is_bound_device(self) -> bool:
        return bool(
            self.scope == "device"
            and self.device_id
            and self.motor_id
        )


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
    # Physical ingestion accepts ONLY a per-device machine credential. An
    # Admin key cannot impersonate a physical node; the handler additionally
    # enforces the credential's exact device_id/motor_id binding.
    RouteRule("POST", "/api/v2/telemetry", frozenset({"device"}), None, True),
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


def load_keys(raw: str, *, dedicated_admin_key: str = "") -> int:
    """Parse machine credentials into the in-process digest store.

    Supported ``SIGMO_API_KEYS`` entries are comma-separated and strict:

    * ``key:admin`` or ``key:dashboard``
    * ``key:device:DEVICE_ID:MOTOR_ID`` (production physical node)
    * ``key:device`` (legacy/unbound; parses, but telemetry is rejected)

    ``dedicated_admin_key`` is the raw ``SIGMO_ADMIN_API_KEY`` value. It is
    additive to the scoped bundle, allowing Admin-key rotation without
    replacing hidden device credentials. It must contain only the raw key —
    never the Render-style ``:admin`` suffix.

    Parsing is transactional: malformed replacement config leaves the last
    known-good store untouched. Empty configuration clears the store so every
    API-key-protected route fails closed with 503. Device and motor identifiers
    are operational identities, not credentials; raw keys are hashed
    immediately and never retained.
    """
    parsed: dict[bytes, MachinePrincipal] = {}
    seen_raw: list[str] = []
    entries = [entry.strip() for entry in (raw or "").split(",") if entry.strip()]
    for index, entry in enumerate(entries, start=1):
        parts = [part.strip() for part in entry.split(":")]
        if len(parts) not in (2, 4):
            raise _config_error(
                index,
                "expected 'key:scope' or 'key:device:device_id:motor_id'",
            )
        key, scope = parts[0], parts[1].lower()
        if not key:
            raise _config_error(index, "key is empty")
        if not scope or scope not in _ALLOWED_SCOPES:
            raise _config_error(index, "scope is missing or unsupported")
        if any(hmac.compare_digest(key, prior) for prior in seen_raw):
            raise _config_error(index, "key is duplicated")

        device_id: str | None = None
        motor_id: str | None = None
        if len(parts) == 4:
            if scope != "device":
                raise _config_error(
                    index, "only device scope may include a device/motor binding"
                )
            device_id, motor_id = parts[2], parts[3]
            if not device_id or not motor_id:
                raise _config_error(index, "device_id and motor_id must be non-empty")
            if len(device_id) > 128 or len(motor_id) > 128:
                raise _config_error(index, "device_id or motor_id exceeds 128 characters")
        elif scope == "device":
            # Migration-safe but fail-closed at request time. This avoids a
            # startup outage while still preventing an unbound physical node
            # from submitting even one telemetry frame.
            logger.warning(
                "Unbound device credential configured at SIGMO_API_KEYS entry #%d; "
                "telemetry will be rejected until device_id/motor_id are bound.",
                index,
            )

        seen_raw.append(key)
        parsed[_digest(key)] = MachinePrincipal(
            scope=scope,
            device_id=device_id,
            motor_id=motor_id,
        )

    admin_key = (dedicated_admin_key or "").strip()
    if admin_key:
        if any(delimiter in admin_key for delimiter in (":", ",")):
            raise ValueError(
                "SIGMO_ADMIN_API_KEY invalid: expected the raw credential "
                "without a scope suffix or list delimiter"
            )
        if admin_key.startswith(("\"", "'")) or admin_key.endswith(("\"", "'")):
            raise ValueError(
                "SIGMO_ADMIN_API_KEY invalid: surrounding quotes are not permitted"
            )
        admin_digest = _digest(admin_key)
        existing = parsed.get(admin_digest)
        if existing is None:
            parsed[admin_digest] = MachinePrincipal(scope="admin")
        elif existing.scope != "admin":
            raise ValueError(
                "SIGMO_ADMIN_API_KEY invalid: credential conflicts with a "
                "non-admin SIGMO_API_KEYS entry"
            )
        # An identical existing Admin entry is accepted as one principal. This
        # makes migration to the dedicated variable safe and idempotent.

    _KEY_PRINCIPALS.clear()
    _KEY_PRINCIPALS.update(parsed)
    return len(parsed)


def reset_keys() -> None:
    """Test-only cleanup helper; production loads once during lifespan."""
    _KEY_PRINCIPALS.clear()


def configure_role_resolver(resolver: RoleResolver | None) -> None:
    """Bind the DB role resolver without importing the repository here."""
    global _ROLE_RESOLVER
    _ROLE_RESOLVER = resolver


def _machine_principal_for(raw_key: str) -> MachinePrincipal | None:
    candidate = _digest(raw_key)
    matched: MachinePrincipal | None = None
    # Check every digest. No early exit based on attacker-controlled input.
    for digest, principal in _KEY_PRINCIPALS.items():
        if hmac.compare_digest(candidate, digest):
            matched = principal
    return matched


def _scope_for(raw_key: str) -> str | None:
    """Compatibility/audit helper returning only the validated scope."""
    principal = _machine_principal_for(raw_key)
    return principal.scope if principal is not None else None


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
        logger.error(
            "DB role lookup failed for validated user %s (%s)",
            user_id,
            type(exc).__name__,
        )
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
        if not _KEY_PRINCIPALS:
            return _error(
                503,
                "api_auth_not_configured",
                "API authentication is not configured.",
            )
        supplied = request.headers.get(_HEADER, "")
        principal = _machine_principal_for(supplied) if supplied else None
        if principal is None:
            return _error(401, "invalid_api_key", "Missing or invalid API key.")
        if principal.scope not in rule.api_scopes:
            return _error(403, "insufficient_scope", "API key scope is not permitted.")
        request.state.machine_principal = principal

    if rule.user_roles is not None:
        denied = await _validate_user(request, rule.user_roles)
        if denied is not None:
            return denied

    return await call_next(request)


def require_principal(request: Request) -> UserPrincipal:
    """Return the middleware-validated human principal or fail closed."""
    principal = getattr(request.state, "user_principal", None)
    if not isinstance(principal, UserPrincipal):
        raise RuntimeError("Validated user principal is missing from request state")
    return principal


def require_machine_principal(request: Request) -> MachinePrincipal:
    """Return the middleware-validated machine principal or fail closed."""
    principal = getattr(request.state, "machine_principal", None)
    if not isinstance(principal, MachinePrincipal):
        raise RuntimeError("Validated machine principal is missing from request state")
    return principal


def device_binding_error(
    principal: MachinePrincipal,
    *,
    device_id: str,
    motor_id: str,
) -> tuple[str, str] | None:
    """Validate one physical telemetry identity without exposing key material.

    Returns ``(code, message)`` on rejection and ``None`` on an exact match.
    The comparison is deliberately server-side: payload identities are never
    trusted merely because they passed the Pydantic shape contract.
    """
    if principal.scope != "device":
        return (
            "device_scope_required",
            "Telemetry requires a per-device credential.",
        )
    if not principal.is_bound_device:
        return (
            "device_binding_required",
            "The device credential is not bound to a device_id/motor_id pair.",
        )
    if principal.device_id != device_id or principal.motor_id != motor_id:
        return (
            "device_binding_mismatch",
            "Telemetry identity does not match the credential binding.",
        )
    return None
