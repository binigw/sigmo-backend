"""Credential-safe Supabase connection, recovery, and TLS regressions."""
from __future__ import annotations

import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.db import repository as repository_module
from backend.db.repository import (
    DatabaseConnectionUnavailable,
    SigmoRepository,
    classify_database_exception,
)


class _FakeConnection:
    def __init__(self) -> None:
        self.executed_schema: str | None = None
        self.probed = False

    async def execute(self, sql: str) -> None:
        self.executed_schema = sql

    async def fetchval(self, _sql: str) -> bool:
        self.probed = True
        return True


class _Acquire:
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _FakeConnection:
        return self.connection

    async def __aexit__(self, *_args: object) -> None:
        return None


class _FakePool:
    def __init__(self, connection: _FakeConnection | None = None) -> None:
        self.connection = connection or _FakeConnection()
        self.terminated = False
        self.closed = False

    def is_closing(self) -> bool:
        return self.terminated or self.closed

    def acquire(self) -> _Acquire:
        return _Acquire(self.connection)

    def terminate(self) -> None:
        self.terminated = True

    async def close(self) -> None:
        self.closed = True


def _database_config(dsn: str) -> SimpleNamespace:
    return SimpleNamespace(
        dsn=dsn,
        min_pool_size=1,
        max_pool_size=5,
        connect_timeout_s=8.0,
        command_timeout_s=30.0,
        reconnect_cooldown_s=15.0,
        require_dsn=lambda: dsn,
    )


@pytest.mark.asyncio
async def test_connect_enforces_tls_timeout_and_pooler_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The test URI has no password and is never opened because create_pool is
    # patched. It verifies connection options only, not external availability.
    dsn = "postgresql://role@pooler.invalid:6543/postgres"
    monkeypatch.setattr(repository_module, "DB", _database_config(dsn))
    pool = _FakePool()
    create_pool = AsyncMock(return_value=pool)
    monkeypatch.setattr(repository_module.asyncpg, "create_pool", create_pool)

    repo = SigmoRepository()
    await repo.connect()

    kwargs = create_pool.await_args.kwargs
    assert kwargs["dsn"] == dsn
    assert kwargs["ssl"] == "require"
    assert kwargs["timeout"] == 8.0
    assert kwargs["command_timeout"] == 30.0
    assert kwargs["statement_cache_size"] == 0
    assert kwargs["min_size"] == 1
    assert kwargs["max_size"] == 5


@pytest.mark.asyncio
async def test_connect_preserves_stronger_uri_tls_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = "postgresql://role@db.invalid:5432/postgres?sslmode=verify-full"
    monkeypatch.setattr(repository_module, "DB", _database_config(dsn))
    create_pool = AsyncMock(return_value=_FakePool())
    monkeypatch.setattr(repository_module.asyncpg, "create_pool", create_pool)

    await SigmoRepository().connect()

    assert "ssl" not in create_pool.await_args.kwargs


@pytest.mark.asyncio
async def test_dns_failure_is_sanitized_and_retry_is_cooled_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = "postgresql://role@db.invalid:5432/postgres"
    monkeypatch.setattr(repository_module, "DB", _database_config(dsn))
    create_pool = AsyncMock(
        side_effect=socket.gaierror(-2, "sensitive connection metadata")
    )
    monkeypatch.setattr(repository_module.asyncpg, "create_pool", create_pool)

    repo = SigmoRepository()
    with pytest.raises(DatabaseConnectionUnavailable) as first:
        await repo.connect()
    with pytest.raises(DatabaseConnectionUnavailable) as second:
        await repo.connect()

    assert first.value.error_code == "database_dns_failed"
    assert second.value.error_code == "database_dns_failed"
    assert "sensitive" not in repr(first.value)
    assert create_pool.await_count == 1


@pytest.mark.asyncio
async def test_schema_failure_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingSchemaConnection(_FakeConnection):
        async def execute(self, _sql: str) -> None:
            raise repository_module.asyncpg.PostgresSyntaxError(
                "sensitive connection metadata"
            )

    dsn = "postgresql://role@pooler.invalid:5432/postgres?sslmode=require"
    monkeypatch.setattr(repository_module, "DB", _database_config(dsn))
    create_pool = AsyncMock(return_value=_FakePool(_FailingSchemaConnection()))
    monkeypatch.setattr(repository_module.asyncpg, "create_pool", create_pool)

    repo = SigmoRepository(schema_sql="SELECT 1")
    with pytest.raises(repository_module.DatabaseProbeFailed) as failed:
        await repo.healthcheck()

    assert failed.value.error_code == "database_schema_migration_failed"
    assert "sensitive" not in repr(failed.value)


@pytest.mark.asyncio
async def test_healthcheck_recovers_pool_applies_schema_and_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = "postgresql://role@pooler.invalid:5432/postgres?sslmode=require"
    monkeypatch.setattr(repository_module, "DB", _database_config(dsn))
    connection = _FakeConnection()
    create_pool = AsyncMock(return_value=_FakePool(connection))
    monkeypatch.setattr(repository_module.asyncpg, "create_pool", create_pool)

    repo = SigmoRepository(schema_sql="SELECT 1")
    await repo.healthcheck()
    await repo.healthcheck()

    assert create_pool.await_count == 1
    assert connection.executed_schema == "SELECT 1"
    assert connection.probed is True


def test_exception_classifier_uses_only_stable_codes() -> None:
    exc = socket.gaierror(-2, "sensitive connection metadata")
    assert classify_database_exception(exc) == "database_dns_failed"
