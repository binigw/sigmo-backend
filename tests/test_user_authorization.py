"""P0-A §3 authorization matrix regression test.

Exercises the real central middleware without importing the ML application.
No external network or database is used: Supabase introspection and DB role
lookup are deterministic fakes, while all route-policy decisions are real.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.api import auth  # noqa: E402
from backend.api import invitations as invitations_api  # noqa: E402

checks = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global checks
    if not condition:
        raise AssertionError(f"[FAIL] {name}: {detail}")
    checks += 1
    print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))


async def fake_introspect(token: str) -> dict:
    identities = {
        "admin-token": {"id": "00000000-0000-4000-8000-000000000001", "email": "admin@example.invalid"},
        "tech-token": {"id": "00000000-0000-4000-8000-000000000002", "email": "tech@example.invalid"},
        "no-role-token": {"id": "00000000-0000-4000-8000-000000000003", "email": "none@example.invalid"},
        "db-fail-token": {"id": "00000000-0000-4000-8000-000000000004", "email": "fail@example.invalid"},
    }
    if token not in identities:
        raise invitations_api.InvalidSession("invalid")
    return identities[token]


async def fake_role(user_id: str) -> str | None:
    if user_id.endswith("0001"):
        return "admin"
    if user_id.endswith("0002"):
        return "technician"
    if user_id.endswith("0004"):
        raise RuntimeError("database unavailable")
    return None


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def run() -> None:
    original_introspect = invitations_api.introspect_token
    original_config = invitations_api.ensure_configured
    try:
        invitations_api.introspect_token = fake_introspect
        invitations_api.ensure_configured = lambda: None
        auth.configure_role_resolver(fake_role)
        auth.load_keys(
            "device-test:device:DEV-A:MTR-1,"
            "dashboard-public:dashboard,admin-server:admin"
        )

        app = FastAPI()
        app.add_middleware(BaseHTTPMiddleware, dispatch=auth.enforce_api_key)

        @app.get("/api/v2/health")
        async def health():
            return {"ok": True}

        async def identity(request: Request):
            principal = auth.require_principal(request)
            return {"user_id": principal.user_id, "role": principal.role}

        app.add_api_route("/api/v2/motors", identity, methods=["GET"])
        app.add_api_route("/api/v2/views/executive", identity, methods=["GET"])
        app.add_api_route("/api/v2/alerts", identity, methods=["GET"])
        app.add_api_route("/api/v2/alerts/dismiss", identity, methods=["POST"])
        app.add_api_route("/api/v2/invitations", identity, methods=["POST"])
        app.add_api_route("/api/v2/admin/motor-assets", identity, methods=["GET"])
        app.add_api_route("/api/v2/admin/motor-assets/MTR-X", identity, methods=["PUT"])

        @app.post("/api/v2/telemetry")
        async def telemetry():
            return {"accepted": True}

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://auth-test") as client:
            async def status(method: str, path: str, headers: dict[str, str] | None = None) -> int:
                return (await client.request(method, path, headers=headers)).status_code

            check("A1 open health", await status("GET", "/api/v2/health") == 200)
            check("A2 dashboard key alone denied", await status("GET", "/api/v2/motors", {"X-API-Key": "dashboard-public"}) == 401)
            check("A3 dashboard key plus invalid Bearer denied", await status("GET", "/api/v2/motors", {"X-API-Key": "dashboard-public", **bearer("bad-token")}) == 401)
            check("A4 valid Technician Bearer read allowed", await status("GET", "/api/v2/motors", bearer("tech-token")) == 200)
            check("A5 valid Admin Bearer read allowed", await status("GET", "/api/v2/motors", bearer("admin-token")) == 200)
            check("A6 missing DB role fails closed", await status("GET", "/api/v2/motors", bearer("no-role-token")) == 403)
            check("A7 DB role outage fails closed", await status("GET", "/api/v2/motors", bearer("db-fail-token")) == 503)
            check("A8 Technician executive read denied", await status("GET", "/api/v2/views/executive", bearer("tech-token")) == 403)
            check("A9 Admin executive read allowed", await status("GET", "/api/v2/views/executive", bearer("admin-token")) == 200)
            check("A10 dashboard key alone alert mutation denied", await status("POST", "/api/v2/alerts/dismiss", {"X-API-Key": "dashboard-public"}) == 401)
            check("A11 Technician alert mutation allowed", await status("POST", "/api/v2/alerts/dismiss", bearer("tech-token")) == 200)
            check("A12 Technician invitation denied", await status("POST", "/api/v2/invitations", bearer("tech-token")) == 403)
            check("A13 Admin invitation allowed", await status("POST", "/api/v2/invitations", bearer("admin-token")) == 200)
            check("A14 Admin key alone asset read denied", await status("GET", "/api/v2/admin/motor-assets", {"X-API-Key": "admin-server"}) == 401)
            check("A15 Technician plus Admin key asset read allowed", await status("GET", "/api/v2/admin/motor-assets", {"X-API-Key": "admin-server", **bearer("tech-token")}) == 200)
            check("A16 Technician plus Admin key mutation denied", await status("PUT", "/api/v2/admin/motor-assets/MTR-X", {"X-API-Key": "admin-server", **bearer("tech-token")}) == 403)
            check("A17 Admin Bearer without Admin key denied", await status("PUT", "/api/v2/admin/motor-assets/MTR-X", bearer("admin-token")) == 401)
            check("A18 Admin Bearer plus Admin key mutation allowed", await status("PUT", "/api/v2/admin/motor-assets/MTR-X", {"X-API-Key": "admin-server", **bearer("admin-token")}) == 200)
            check("A19 device key telemetry allowed", await status("POST", "/api/v2/telemetry", {"X-API-Key": "device-test"}) == 200)
            check("A20 Bearer cannot replace device credential", await status("POST", "/api/v2/telemetry", bearer("admin-token")) == 401)

        print(f"\nRESULT: ALL USER AUTHORIZATION TESTS PASSED ({checks} checks)")
    finally:
        invitations_api.introspect_token = original_introspect
        invitations_api.ensure_configured = original_config
        auth.configure_role_resolver(None)
        auth.reset_keys()


if __name__ == "__main__":
    asyncio.run(run())
