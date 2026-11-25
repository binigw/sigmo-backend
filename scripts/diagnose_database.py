#!/usr/bin/env python3
"""Run inside the Render service shell; never prints DATABASE_URL components.

Usage (read-only):
    python diagnose_render_database_sanitized.py \
      --expected-project-ref dqifynbqehvzhcmqytto

Optional idempotent schema application after a successful connection:
    python diagnose_render_database_sanitized.py \
      --expected-project-ref dqifynbqehvzhcmqytto \
      --apply-schema backend/db/schema.sql
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import ssl
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import asyncpg


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def classify_database_exception(exc: BaseException) -> str:
    """Return only a stable code; never render the exception message."""
    chain = _exception_chain(exc)
    if any(isinstance(item, socket.gaierror) for item in chain):
        return "database_dns_failed"
    if any(isinstance(item, (TimeoutError, asyncio.TimeoutError)) for item in chain):
        return "database_connect_timeout"
    if any(isinstance(item, ssl.SSLError) for item in chain):
        return "database_tls_failed"
    if any(
        isinstance(
            item,
            (asyncpg.InvalidPasswordError, asyncpg.InvalidAuthorizationSpecificationError),
        )
        for item in chain
    ):
        return "database_auth_failed"
    if any(isinstance(item, asyncpg.InvalidCatalogNameError) for item in chain):
        return "database_name_invalid"
    if any(
        isinstance(item, (asyncpg.CannotConnectNowError, asyncpg.TooManyConnectionsError))
        for item in chain
    ):
        return "database_capacity_unavailable"
    if any(isinstance(item, ConnectionRefusedError) for item in chain):
        return "database_connection_refused"
    if any(
        isinstance(item, (asyncpg.PostgresConnectionError, ConnectionError, OSError))
        for item in chain
    ):
        return "database_network_failed"
    if any(isinstance(item, asyncpg.InterfaceError) for item in chain):
        return "database_pool_unavailable"
    if any(isinstance(item, asyncpg.PostgresError) for item in chain):
        return "database_query_failed"
    return "database_ping_failed"


SCHEMA_READINESS_SQL = """
SELECT
    to_regclass('public.motors') IS NOT NULL
    AND to_regclass('public.telemetry_features') IS NOT NULL
    AND to_regclass('public.fault_logs') IS NOT NULL
    AND EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'telemetry_features'
          AND column_name = 'isolation_novelty'
    )
    AND EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'telemetry_features'
          AND column_name = 'fault_confirmation'
    )
    AND EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'fault_logs'
          AND column_name = 'isolation_novelty'
    )
    AND EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'fault_logs'
          AND column_name = 'four_signal_confirmed'
    )
"""


def _metadata(dsn: str, expected_ref: str | None) -> tuple[dict[str, object], str | None]:
    result: dict[str, object] = {
        "database_url_present": bool(dsn),
        "uri_parse_valid": False,
        "scheme_valid": False,
        "supabase_endpoint_shape": "unknown",
        "pooler_mode": "unknown",
        "port": None,
        "tls_requirement": "backend_forces_require",
        "project_ref_detected": False,
        "expected_project_ref_match": None,
    }
    if not dsn:
        return result, None
    try:
        parsed = urlsplit(dsn)
        host = (parsed.hostname or "").lower()
        username = unquote(parsed.username or "")
        port = parsed.port
        query = parse_qs(parsed.query)
    except (TypeError, ValueError):
        return result, None

    result["uri_parse_valid"] = True
    result["scheme_valid"] = parsed.scheme in {"postgres", "postgresql"}
    result["port"] = port
    ssl_modes = query.get("sslmode", [])
    if ssl_modes:
        mode = ssl_modes[-1].lower()
        result["tls_requirement"] = (
            mode if mode in {"require", "verify-ca", "verify-full"}
            else "backend_overrides_weak_or_invalid_mode_with_require"
        )

    detected_ref: str | None = None
    if host.startswith("db.") and host.endswith(".supabase.co"):
        result["supabase_endpoint_shape"] = "direct_or_dedicated"
        detected_ref = host.removeprefix("db.").removesuffix(".supabase.co")
    elif host.endswith(".pooler.supabase.com"):
        result["supabase_endpoint_shape"] = "shared_pooler"
        if username.startswith("postgres."):
            detected_ref = username.split(".", 1)[1]
    elif host.endswith(".supabase.co"):
        result["supabase_endpoint_shape"] = "supabase_other"

    if port == 6543:
        result["pooler_mode"] = "transaction"
    elif port == 5432 and result["supabase_endpoint_shape"] == "shared_pooler":
        result["pooler_mode"] = "session"
    elif port == 5432:
        result["pooler_mode"] = "direct_or_dedicated"

    result["project_ref_detected"] = bool(detected_ref)
    if expected_ref:
        result["expected_project_ref_match"] = detected_ref == expected_ref
    return result, host or None


def _dns_summary(host: str | None) -> dict[str, object]:
    if not host:
        return {"attempted": False, "resolved": False, "error_code": "host_missing"}
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return {"attempted": True, "resolved": False, "error_code": "dns_failed"}
    families = {item[0] for item in infos}
    return {
        "attempted": True,
        "resolved": True,
        "ipv4_available": socket.AF_INET in families,
        "ipv6_available": socket.AF_INET6 in families,
        "error_code": None,
    }


async def _run(args: argparse.Namespace) -> dict[str, object]:
    dsn = os.environ.get("DATABASE_URL", "")
    metadata, host = _metadata(dsn, args.expected_project_ref)
    output: dict[str, object] = {
        "credential_values_recorded": False,
        "configuration": metadata,
        "dns": _dns_summary(host),
        "connection": {
            "attempted": False,
            "connected": False,
            "error_code": "database_url_missing" if not dsn else None,
            "exception_class": None,
        },
        "schema": {
            "migration_requested": bool(args.apply_schema),
            "migration_applied": False,
            "ready": False,
        },
    }
    if not dsn or not metadata["uri_parse_valid"] or not metadata["scheme_valid"]:
        if dsn:
            output["connection"]["error_code"] = "database_url_invalid"  # type: ignore[index]
        return output

    connect_kwargs: dict[str, object] = {
        "dsn": dsn,
        "timeout": args.connect_timeout,
        "command_timeout": args.command_timeout,
        "statement_cache_size": 0,
    }
    if metadata["tls_requirement"] not in {"require", "verify-ca", "verify-full"}:
        connect_kwargs["ssl"] = "require"
    elif metadata["tls_requirement"] == "backend_forces_require":
        connect_kwargs["ssl"] = "require"

    output["connection"]["attempted"] = True  # type: ignore[index]
    connection: asyncpg.Connection | None = None
    try:
        connection = await asyncpg.connect(**connect_kwargs)
        output["connection"]["connected"] = True  # type: ignore[index]
        if args.apply_schema:
            schema_sql = Path(args.apply_schema).read_text(encoding="utf-8")
            await connection.execute(schema_sql)
            output["schema"]["migration_applied"] = True  # type: ignore[index]
        output["schema"]["ready"] = bool(  # type: ignore[index]
            await connection.fetchval(SCHEMA_READINESS_SQL)
        )
    except Exception as exc:
        output["connection"]["error_code"] = classify_database_exception(exc)  # type: ignore[index]
        output["connection"]["exception_class"] = type(exc).__name__  # type: ignore[index]
    finally:
        if connection is not None:
            try:
                await connection.close(timeout=5.0)
            except Exception:
                pass
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-project-ref")
    parser.add_argument("--apply-schema", metavar="SCHEMA_SQL_PATH")
    parser.add_argument("--connect-timeout", type=float, default=8.0)
    parser.add_argument("--command-timeout", type=float, default=30.0)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(_run(args)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
