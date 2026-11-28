"""Machine-binding, fail-closed outage, and database-health regressions."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from backend import main as sigmo_main
from backend.api import auth
from backend.api.ingestion import DatabaseHealth, IngestionService
from backend.config import DSP
from backend.db.repository import DatabaseProbeFailed, DatabaseSchemaNotReady


@pytest.fixture(autouse=True)
def _reset_machine_keys() -> None:
    auth.reset_keys()
    yield
    auth.reset_keys()


def _payload(device_id: str = "NODE-01", motor_id: str = "MOTOR-01") -> dict:
    # Deterministic shape-only API fixture. It never enters production or
    # represents physical evidence; the handler's ingest method is patched.
    samples = [0.0] * DSP.frame_lengths[0]
    return {
        "device_id": device_id,
        "motor_id": motor_id,
        "sequence": 0,
        "captured_at": "2026-09-21T00:00:00Z",
        "sampling_rate_hz": DSP.sampling_rate_hz,
        "i_a": samples,
        "i_b": samples,
        "i_c": samples,
    }


@pytest.mark.asyncio
async def test_bound_credential_accepts_only_its_device_and_motor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth.load_keys("bound-secret:device:NODE-01:MOTOR-01")
    ingest = AsyncMock(return_value=(6.25, None))
    monkeypatch.setattr(sigmo_main.service, "ingest", ingest)

    transport = httpx.ASGITransport(app=sigmo_main.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://sigmo-regression"
    ) as client:
        response = await client.post(
            "/api/v2/telemetry",
            json=_payload(),
            headers={"X-API-Key": "bound-secret"},
        )

    assert response.status_code == 200
    assert response.json()["accepted"] is True
    ingest.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("device_id", "motor_id"),
    [
        ("NODE-OTHER", "MOTOR-01"),
        ("NODE-01", "MOTOR-OTHER"),
    ],
)
async def test_bound_credential_rejects_device_or_motor_mismatch(
    device_id: str,
    motor_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth.load_keys("bound-secret:device:NODE-01:MOTOR-01")
    ingest = AsyncMock(return_value=(0.0, None))
    monkeypatch.setattr(sigmo_main.service, "ingest", ingest)

    transport = httpx.ASGITransport(app=sigmo_main.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://sigmo-regression"
    ) as client:
        response = await client.post(
            "/api/v2/telemetry",
            json=_payload(device_id, motor_id),
            headers={"X-API-Key": "bound-secret"},
        )

    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "device_binding_mismatch"
    ingest.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_unbound_device_credential_is_rejected_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth.load_keys("unbound-secret:device")
    ingest = AsyncMock(return_value=(0.0, None))
    monkeypatch.setattr(sigmo_main.service, "ingest", ingest)

    transport = httpx.ASGITransport(app=sigmo_main.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://sigmo-regression"
    ) as client:
        response = await client.post(
            "/api/v2/telemetry",
            json=_payload(),
            headers={"X-API-Key": "unbound-secret"},
        )

    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "device_binding_required"
    ingest.assert_not_awaited()


@pytest.mark.asyncio
async def test_removed_or_inactive_credential_is_rejected_before_ingestion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The credential is absent from the active server configuration. No raw
    # value or digest is exposed in the response.
    auth.load_keys("different-secret:device:NODE-02:MOTOR-02")
    ingest = AsyncMock(return_value=(0.0, None))
    monkeypatch.setattr(sigmo_main.service, "ingest", ingest)

    transport = httpx.ASGITransport(app=sigmo_main.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://sigmo-regression"
    ) as client:
        response = await client.post(
            "/api/v2/telemetry",
            json=_payload(),
            headers={"X-API-Key": "removed-secret"},
        )

    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "invalid_api_key"
    assert "removed-secret" not in response.text
    ingest.assert_not_awaited()


class _MotorRepository:
    def __init__(self, *, asset: dict | None = None, error: Exception | None = None):
        self.asset = asset
        self.error = error

    async def get_motor_asset(self, _motor_id: str) -> dict | None:
        if self.error is not None:
            raise self.error
        return self.asset


@pytest.mark.asyncio
async def test_inactive_motor_and_uncached_outage_both_fail_closed() -> None:
    inactive = IngestionService(_MotorRepository(asset={"active": False}))  # type: ignore[arg-type]
    assert await inactive._motor_known("MOTOR-01") is False

    outage = IngestionService(_MotorRepository(error=RuntimeError("db down")))  # type: ignore[arg-type]
    assert await outage._motor_known("MOTOR-01") is False

    # Store-and-forward is allowed only after authoritative validation was
    # cached; a later outage does not erase that already-proven active state.
    outage._registered_motors.add("MOTOR-01")
    assert await outage._motor_known("MOTOR-01") is True


class _HealthRepository:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.probes = 0

    async def healthcheck(self) -> None:
        self.probes += 1
        if self.error is not None:
            raise self.error


@pytest.mark.asyncio
async def test_database_health_reports_real_probe_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "backend.api.ingestion.DB", SimpleNamespace(dsn="configured-without-leaking")
    )
    healthy_repo = _HealthRepository()
    healthy = IngestionService(healthy_repo)  # type: ignore[arg-type]
    healthy_result = await healthy.check_database_health()
    assert healthy_repo.probes == 1
    assert healthy_result == DatabaseHealth(
        configured=True,
        connected=True,
        status="connected",
        error_code=None,
    )

    failed_repo = _HealthRepository(RuntimeError("postgres://secret@host/db"))
    failed = IngestionService(failed_repo)  # type: ignore[arg-type]
    failed_result = await failed.check_database_health()
    assert failed_repo.probes == 1
    assert failed_result.configured is True
    assert failed_result.connected is False
    assert failed_result.status == "unreachable"
    assert failed_result.error_code == "database_ping_failed"
    assert "secret" not in repr(failed_result)

    schema_repo = _HealthRepository(
        DatabaseSchemaNotReady("missing telemetry evidence columns")
    )
    schema_unready = IngestionService(schema_repo)  # type: ignore[arg-type]
    schema_result = await schema_unready.check_database_health()
    assert schema_repo.probes == 1
    assert schema_result.configured is True
    assert schema_result.connected is False
    assert schema_result.status == "schema_unready"
    assert schema_result.error_code == "database_schema_unready"

    dns_repo = _HealthRepository(
        DatabaseProbeFailed("database_dns_failed", "gaierror")
    )
    dns_failed = IngestionService(dns_repo)  # type: ignore[arg-type]
    dns_result = await dns_failed.check_database_health()
    assert dns_repo.probes == 1
    assert dns_result.configured is True
    assert dns_result.connected is False
    assert dns_result.status == "unreachable"
    assert dns_result.error_code == "database_dns_failed"
    assert "secret" not in repr(dns_result)


@pytest.mark.asyncio
async def test_health_endpoint_exposes_recovery_release_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = AsyncMock(
        return_value=DatabaseHealth(
            configured=True,
            connected=True,
            status="connected",
            error_code=None,
        )
    )
    monkeypatch.setattr(sigmo_main.service, "check_database_health", probe)

    transport = httpx.ASGITransport(app=sigmo_main.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://sigmo-regression"
    ) as client:
        response = await client.get("/api/v2/health")

    assert response.status_code == 200
    assert response.json()["release_marker"] == "admin-key-alignment-v1"
    probe.assert_awaited_once()


@pytest.mark.asyncio
async def test_database_health_reports_unconfigured_without_probing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("backend.api.ingestion.DB", SimpleNamespace(dsn=""))
    repo = _HealthRepository()
    service = IngestionService(repo)  # type: ignore[arg-type]
    result = await service.check_database_health()
    assert repo.probes == 0
    assert result.configured is False
    assert result.connected is False
    assert result.status == "unconfigured"
    assert result.error_code == "database_url_missing"
