"""Public API and telemetry-contract checks using production components."""
from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from backend import main as sigmo_main
from backend.api.schemas import TelemetryFrame
from backend.config import DSP
from backend.ml.features import CLASS_NAMES
from tests.recorded_current import telemetry_frames


@pytest.mark.asyncio
async def test_open_health_and_active_model_endpoints() -> None:
    transport = httpx.ASGITransport(app=sigmo_main.app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://sigmo-regression",
        timeout=60.0,
    ) as client:
        health_response = await client.get("/api/v2/health")
        model_response = await client.get("/api/v2/models/active")
    assert health_response.status_code == 200
    health = health_response.json()
    assert health["service"] == "sigmo-v2-backend"
    assert health["release_marker"] == "admin-key-alignment-v1"
    assert isinstance(health["database_configured"], bool)
    assert isinstance(health["database_connected"], bool)
    assert health["database_status"] in {
        "connected", "unconfigured", "unreachable", "schema_unready"
    }
    assert (
        health["database_error_code"] is None
        or health["database_error_code"]
        in {
            "database_url_missing",
            "database_ping_timeout",
            "database_ping_failed",
            "database_schema_unready",
        }
    )
    assert isinstance(health["offline_buffer_depth"], int)
    assert model_response.status_code == 200
    model = model_response.json()
    assert model["model_version"] == sigmo_main.service.model_version
    assert model["source"] == "models/registry.json"
    assert len(CLASS_NAMES) == 13


@pytest.mark.asyncio
async def test_human_and_device_surfaces_fail_closed_without_credentials() -> None:
    transport = httpx.ASGITransport(app=sigmo_main.app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://sigmo-regression",
        timeout=60.0,
    ) as client:
        motors = await client.get("/api/v2/motors")
        telemetry = await client.post("/api/v2/telemetry", json={})
    assert motors.status_code == 401
    assert telemetry.status_code in {401, 503}
    assert telemetry.status_code not in {200, 201, 202}


def test_recorded_esp32_frame_satisfies_telemetry_contract() -> None:
    frame = telemetry_frames(
        "healthy", device_id="ESP32-MCC5-01", motor_id="MCC5-HEALTHY"
    )[0]
    assert len(frame.i_a) == len(frame.i_b) == len(frame.i_c) == 2048
    assert frame.sampling_rate_hz == DSP.sampling_rate_hz
    assert frame.captured_at.utcoffset() is not None


def test_telemetry_contract_rejects_truncated_recorded_phase() -> None:
    frame = telemetry_frames(
        "healthy", device_id="ESP32-MCC5-01", motor_id="MCC5-HEALTHY"
    )[0]
    payload = frame.model_dump()
    payload["i_c"] = payload["i_c"][:-1]
    with pytest.raises(ValidationError):
        TelemetryFrame(**payload)


def test_telemetry_contract_rejects_wrong_sampling_rate() -> None:
    frame = telemetry_frames(
        "healthy", device_id="ESP32-MCC5-01", motor_id="MCC5-HEALTHY"
    )[0]
    payload = frame.model_dump()
    payload["sampling_rate_hz"] = 12_800.0
    with pytest.raises(ValidationError):
        TelemetryFrame(**payload)
