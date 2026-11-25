"""Focused regressions for ingestion integrity and confirmation gating.

These tests use controlled in-memory objects only. They prove software
contracts; they are not physical commissioning or diagnostic-accuracy
claims.
"""
from __future__ import annotations

import asyncio
from collections import deque
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import asyncpg
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.analysis.gating import GatingResult
from backend.api import ingestion as ingestion_module
from backend.api.ingestion import (
    IngestionService,
    _BufferedRow,
)
from backend.api.schemas import (
    MotorOverviewEntry,
    MotorsOverviewPayload,
    TelemetryFrame,
)
from backend.config import DSP
from backend.dsp.pipeline import PhaseFeatures, ThreePhaseFeatures


def _phase() -> PhaseFeatures:
    return PhaseFeatures(
        rms_a=10.0,
        peak_a=14.14,
        crest_factor=1.414,
        kurtosis=3.0,
        thd_percent=1.0,
        fundamental_hz=50.0,
        fundamental_amplitude=10.0,
        rotor_sideband_ratio_db=-60.0,
        envelope_peak_hz=120.0,
        envelope_peak_amplitude=0.1,
        zoom_fft_peak_hz=(50.0,),
        zoom_fft_peak_amplitude=(10.0,),
    )


def _features() -> ThreePhaseFeatures:
    phase = _phase()
    return ThreePhaseFeatures(
        phase_a=phase,
        phase_b=phase,
        phase_c=phase,
        current_unbalance_percent=0.0,
        mean_fundamental_hz=50.0,
        inrush_detected=False,
    )


def _frame(
    *,
    device_id: str = "DEV-A",
    motor_id: str = "MTR-1",
    sequence: int = 0,
    captured_at: datetime | None = None,
    phase_a: list[float] | None = None,
) -> TelemetryFrame:
    samples = [0.0] * 2048
    return TelemetryFrame(
        motor_id=motor_id,
        device_id=device_id,
        sequence=sequence,
        captured_at=captured_at or datetime.now(timezone.utc),
        sampling_rate_hz=DSP.sampling_rate_hz,
        i_a=phase_a if phase_a is not None else samples,
        i_b=samples,
        i_c=samples,
    )


def test_all_samples_must_be_finite_and_capture_time_must_be_aware() -> None:
    middle_nan = [0.0] * 2048
    middle_nan[1024] = float("nan")
    with pytest.raises(ValidationError, match="non-finite"):
        _frame(phase_a=middle_nan)

    middle_inf = [0.0] * 2048
    middle_inf[777] = float("inf")
    with pytest.raises(ValidationError, match="non-finite"):
        TelemetryFrame(
            motor_id="MTR-1",
            device_id="DEV-A",
            sequence=0,
            captured_at=datetime.now(timezone.utc),
            sampling_rate_hz=DSP.sampling_rate_hz,
            i_a=[0.0] * 2048,
            i_b=middle_inf,
            i_c=[0.0] * 2048,
        )

    with pytest.raises(ValidationError, match="UTC offset"):
        _frame(captured_at=datetime(2026, 1, 1, 12, 0, 0))


class _Runtime:
    version = "focused-test"

    def __init__(self) -> None:
        self.stream_ids: list[str] = []
        self.anomaly_calls = 0

    def classify_temporal(self, stream_id: str, _features: dict[str, float]):
        self.stream_ids.append(stream_id)
        return {
            "predicted_class": "BEARING_OUTER_RACE",
            "confidence": 0.60,
            "probabilities": {"BEARING_OUTER_RACE": 1.0},
            "model_version": self.version,
            "temporal_aggregation": {
                "aggregated_class": "BEARING_OUTER_RACE",
                "vote_count": 1,
                "windows_buffered": 1,
                "vote_share": 1.0,
                "stable": True,
            },
        }

    def anomaly_gate(self, _features: dict[str, float]):
        self.anomaly_calls += 1
        return True, "novelty gate TRIPPED"


@pytest.mark.asyncio
async def test_device_motor_stream_identity_and_authoritative_capture_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = object.__new__(IngestionService)
    service._accumulators = {}
    service._lock = asyncio.Lock()
    service._live_verdicts = {}
    service._runtime = _Runtime()
    service.database_connected = True

    persisted_times: list[datetime] = []

    async def known(_motor_id: str) -> bool:
        return True

    async def baseline(_motor_id: str):
        return {}

    async def persist(
        _motor_id: str,
        _features_value: ThreePhaseFeatures,
        _gating: GatingResult,
        recorded_at: datetime,
        _verdict: dict[str, object] | None,
    ) -> tuple[bool, bool]:
        persisted_times.append(recorded_at)
        return True, False

    service._motor_known = known  # type: ignore[method-assign]
    service._baseline_for = baseline  # type: ignore[method-assign]
    service._persist = persist  # type: ignore[method-assign]

    features = _features()
    monkeypatch.setattr(
        ingestion_module,
        "_analyze_window",
        lambda *_args: (features, {}),
    )
    monkeypatch.setattr(
        ingestion_module,
        "evaluate_window",
        lambda *_args: GatingResult("HEALTHY", (), 0.0),
    )

    base = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    # Eight frames from each device are interleaved under one motor. A
    # motor-only accumulator would incorrectly complete one 32,768 sample
    # window here; device+motor streams must both remain half full.
    for sequence in range(8):
        for device in ("DEV-A", "DEV-B"):
            fill, analysis = await service.ingest(
                _frame(
                    device_id=device,
                    sequence=sequence,
                    captured_at=base + timedelta(seconds=sequence),
                )
            )
            assert analysis is None
            assert fill <= 50.0

    assert len(service._accumulators) == 2
    assert service._runtime.stream_ids == []

    analyses = []
    for device_index, device in enumerate(("DEV-A", "DEV-B")):
        for sequence in range(8, 16):
            _fill, analysis = await service.ingest(
                _frame(
                    device_id=device,
                    sequence=sequence,
                    captured_at=(
                        base
                        + timedelta(minutes=device_index)
                        + timedelta(seconds=sequence)
                    ),
                )
            )
            if analysis is not None:
                analyses.append(analysis)

    assert len(analyses) == 2
    assert service._runtime.stream_ids == [
        "DEV-A\x1fMTR-1",
        "DEV-B\x1fMTR-1",
    ]
    assert service._runtime.anomaly_calls == 2
    # Persistence uses the first frame's node timestamp, while analysis
    # completion uses the last frame's node timestamp — never server now().
    assert persisted_times == [base, base]
    assert analyses[0].window_completed_at == base + timedelta(seconds=15)
    assert analyses[1].window_completed_at == (
        base + timedelta(minutes=1, seconds=15)
    )


def _verdict(
    *,
    windows: int,
    confidence: float = 0.60,
    isolation_novelty: bool = True,
) -> dict[str, object]:
    return {
        "predicted_class": "BEARING_OUTER_RACE",
        "confidence": confidence,
        "model_version": "focused-test",
        "isolation_forest": {
            "evaluated": True,
            "novelty": isolation_novelty,
            "detail": "controlled software regression evidence",
        },
        "temporal_aggregation": {
            "aggregated_class": "BEARING_OUTER_RACE",
            "vote_count": windows,
            "windows_buffered": windows,
            "vote_share": 1.0,
            "stable": True,
        },
    }


def test_fault_confirmation_requires_strict_four_signal_conjunction() -> None:
    strong_gate = GatingResult("ANOMALY", ("THD",), 5.01)
    one_window = IngestionService._fault_confirmation(
        strong_gate, _verdict(windows=1, confidence=0.71)
    )
    five_window_only = IngestionService._fault_confirmation(
        GatingResult("HEALTHY", (), 0.0),
        _verdict(windows=5, confidence=0.60, isolation_novelty=False),
    )
    complete = IngestionService._fault_confirmation(
        strong_gate, _verdict(windows=5, confidence=0.71)
    )
    threshold_edges = IngestionService._fault_confirmation(
        GatingResult("ANOMALY", ("THD",), 5.0),
        _verdict(windows=5, confidence=0.70),
    )

    assert one_window["confirmed"] is False
    assert one_window["missing_signals"] == ["temporal_consistency"]
    assert five_window_only["confirmed"] is False
    assert five_window_only["temporal_consistency_confirmed"] is True
    assert complete["confirmed"] is True
    assert complete["reason"] == "four_signal_confirmed"
    assert complete["missing_signals"] == []
    assert threshold_edges["confirmed"] is False
    assert threshold_edges["missing_signals"] == [
        "deviation", "model_confidence"
    ]


class _FaultRepo:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def get_latest_fault_episode(self, _motor_id: str):
        return None

    async def log_fault(self, **kwargs):
        self.calls.append(kwargs)
        return 1


@pytest.mark.asyncio
async def test_fault_episode_and_alerts_are_confirmation_gated() -> None:
    repo = _FaultRepo()
    service = object.__new__(IngestionService)
    service._repo = repo
    detected_at = datetime(2026, 2, 3, 4, 5, tzinfo=timezone.utc)
    gating = GatingResult("HEALTHY", (), 0.0)

    unconfirmed = _verdict(windows=1)
    unconfirmed["fault_confirmation"] = (
        IngestionService._fault_confirmation(gating, unconfirmed)
    )
    await service._log_fault_episode(
        "MTR-1", _features(), gating, unconfirmed, detected_at
    )
    assert repo.calls == []

    strong_gate = GatingResult("ANOMALY", ("THD",), 5.01)
    confirmed = _verdict(windows=5, confidence=0.71)
    confirmed["fault_confirmation"] = (
        IngestionService._fault_confirmation(strong_gate, confirmed)
    )
    await service._log_fault_episode(
        "MTR-1", _features(), strong_gate, confirmed, detected_at
    )
    assert len(repo.calls) == 1
    assert repo.calls[0]["detected_at"] == detected_at

    overview = MotorsOverviewPayload(
        generated_at=detected_at,
        model_version="focused-test",
        database_connected=True,
        motors=[
            MotorOverviewEntry(
                motor_id="UNCONFIRMED",
                status="ANOMALY",
                predicted_class="BEARING_OUTER_RACE",
                model_confidence=0.99,
                health_percent=10.0,
                stage=4,
                stage_label="Critical",
                is_fault=False,
                recorded_at=detected_at,
                source="live_runtime",
            ),
            MotorOverviewEntry(
                motor_id="CONFIRMED",
                status="HEALTHY",
                predicted_class="BEARING_OUTER_RACE",
                model_confidence=0.80,
                health_percent=70.0,
                stage=2,
                stage_label="Moderate Risk",
                is_fault=True,
                recorded_at=detected_at,
                source="live_runtime",
            ),
        ],
    )
    alerts = service._derive_alerts(overview)
    assert [alert.motor_id for alert in alerts] == ["CONFIRMED"]


class _FlushRepo:
    def __init__(self) -> None:
        self.calls = 0

    async def log_telemetry(self, *_args, **_kwargs):
        self.calls += 1
        if self.calls == 1:
            raise asyncpg.ForeignKeyViolationError("controlled FK failure")
        return True


@pytest.mark.asyncio
async def test_offline_buffer_evictions_and_permanent_drops_are_counted() -> None:
    service = object.__new__(IngestionService)
    service._offline_buffer = deque(maxlen=2)
    service._offline_buffered_total = 0
    service._offline_flushed_total = 0
    service._offline_evicted_total = 0
    service._offline_permanent_drops_total = 0
    now = datetime(2026, 3, 4, tzinfo=timezone.utc)

    def row(index: int) -> _BufferedRow:
        return _BufferedRow(
            motor_id=f"MTR-{index}",
            features=_features(),
            status="HEALTHY",
            zscore_max=0.0,
            recorded_at=now + timedelta(seconds=index),
        )

    service._buffer_offline(row(1))
    service._buffer_offline(row(2))
    service._buffer_offline(row(3))
    assert service.offline_buffer_depth == 2
    assert service.offline_buffer_buffered_total == 3
    assert service.offline_buffer_evicted_total == 1

    service._repo = _FlushRepo()
    await service._flush_offline_buffer()
    assert service.offline_buffer_depth == 0
    assert service.offline_buffer_permanent_drops_total == 1
    assert service.offline_buffer_flushed_total == 1
