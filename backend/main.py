"""Sigmo V2 — FastAPI application entrypoint.

Run:  uvicorn backend.main:app --host 0.0.0.0 --port 8000
(from the sigmo_v2/ directory, with DATABASE_URL set in Secrets)

Endpoints:
  POST /api/v2/telemetry   — ESP32 raw-array ingestion (the ONLY place
                             raw waveforms enter the system; RAM-only);
                             each completed steady-state window now also
                             carries the ACTIVE v6c dominant-fault verdict
  GET  /api/v2/health      — liveness/readiness + offline buffer depth
  GET  /api/v2/motors/{motor_id}/assessment
                           — comprehensive per-motor payload in ONE
                             structured JSON response: latest physical
                             snapshot, v6c dominant-fault verdict with
                             probabilities + temporal aggregation, and
                             the deterministic Section 14 RUL estimate
  GET  /api/v2/motors/{motor_id}/history
                           — steady-state window series for the Analytics
                             trends charts (Section 14.5 health index,
                             worst-phase power quality, mechanical
                             signature and the persisted verdict per
                             window, oldest-first)
  GET  /api/v2/faults    — fault episode history (Section 10 permanent
                           retention; Section 11.6 four-signal evidence
                           per episode, newest first)
  GET  /api/v2/alerts    — live plant alerts (derived on read: Stage >= 2
                           or an active fault verdict) minus operator
                           dismissals; DELETE /api/v2/alerts/{alert_id}
                           and POST /api/v2/alerts/dismiss|restore manage
                           the operator inbox. Dismissals auto-expire
                           when the condition clears; fault_logs stays
                           immutable (Section 10).
  GET  /api/v2/models/active — ACTIVE classifier version metadata
  GET  /api/v2/views/executive
                           — Section 6.a Executive payload (one JSON:
                             plant health index, ETB risk exposure,
                             binding RUL window, stage counts, energy
                             penalty, decision directive)
  GET  /api/v2/views/technician/{motor_id}
                           — Section 6.b Technician payload (one JSON:
                             MCC location, nameplate specs, exact fault
                             taxonomy code, spectral evidence, Amharic
                             repair protocol, tools & spares, urgency
                             stage)
  PUT  /api/v2/admin/motor-assets/{motor_id}
                           — commissioning asset-registry entry
  GET  /api/v2/admin/motor-assets — registered assets
  GET  /api/v2/admin/plant-config  — configured business rates
  PUT  /api/v2/admin/plant-config/{key} — set one business rate
  POST /api/v2/maintenance/retention-cleanup
                           — triggers the 90-day healthy-telemetry cleanup
  POST /api/v2/invitations — in-app admin invite: sends a Supabase
                           invitation email so the technician sets their
                           own password; assigns the default Technician
                           role. Requires the caller's Supabase session
                           (Bearer, introspected server-side) AND DB
                           role 'admin' — the admin API key never ships
                           to the browser (see backend/api/invitations.py)

CORS: configured for the external Replit Agent frontend (Phase 4).
Origins are env-driven via CORS_ALLOW_ORIGINS (comma-separated,
default ``*`` for MVP); credentials are never required by the API.

Startup behaviour honours Section 9 outage tolerance: if Supabase is
unreachable at boot, the service still starts. Ingestion/analyse/RAM
store-and-forward continues only for motor identities whose active registry
state was already validated in-process; an uncached identity fails closed.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api.auth import (
    configure_role_resolver,
    device_binding_error,
    enforce_api_key,
    load_keys,
    require_machine_principal,
    require_principal,
)
from .api.ingestion import IngestionService
from .api import invitations as invitations_api
from .api.schemas import (
    ExecutiveViewPayload,
    FrameAck,
    HealthResponse,
    InviteTechnicianRequest,
    MotorAssetRegistration,
    MotorAssessment,
    PlantConfigEntry,
    TechnicianViewPayload,
    TelemetryFrame,
    MotorsOverviewPayload,
    TrendsPayload,
    FaultLogsPayload,
    AlertDismissRequest,
    AlertDismissalResult,
    AlertsPayload,
    AIExplainRequest,
    AIExplainResponse,
)
from .ai import client as ai_client
from .ai.client import AIExplanationError, AIProviderNotConfigured
from .analysis.repair_protocols_am import AMHARIC_PROTOCOLS
from .analysis.staging import (
    assessed_health_percent,
    classify_stage,
)
from .ai.client import AIExplanationError, AIProviderNotConfigured
from .config import API
from .db.repository import SigmoRepository

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("sigmo.main")

SCHEMA_PATH = Path(__file__).parent / "db" / "schema.sql"

# Retain the idempotent migration in memory so a transient startup outage can
# recover on a later readiness probe without requiring a process restart.
repository = SigmoRepository(schema_sql=SCHEMA_PATH.read_text(encoding="utf-8"))
service = IngestionService(repository)
configure_role_resolver(repository.user_role)


def _request_id(request: Request) -> str:
    """Use a bounded caller correlation id or generate a server id."""
    supplied = request.headers.get("X-Request-ID", "").strip()
    return supplied[:128] if supplied else str(uuid.uuid4())


def _database_unavailable(operation: str, exc: BaseException) -> HTTPException:
    """Return a stable 503 without exposing driver/DSN message text."""
    logger.error("Database %s failed (%s)", operation, type(exc).__name__)
    return HTTPException(status_code=503, detail="Database unavailable.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Section 7 hardening: parse API keys from the environment BEFORE the
    # service accepts traffic (fail-closed when unset — see auth module).
    load_keys(
        API.api_keys_raw,
        dedicated_admin_key=API.admin_api_key,
    )
    try:
        await repository.connect()
        await repository.apply_schema()
        service.database_connected = True
        logger.info("Connected to Supabase PostgreSQL; schema verified.")
        try:
            reconciled = await service.reconcile_fault_episodes()
            if reconciled:
                logger.info(
                    "Fault-episode reconciliation opened %d active "
                    "episode(s) that predated the ingestion-path write.",
                    reconciled,
                )
        except Exception as exc:
            logger.warning(
                "Fault-episode reconciliation skipped (%s)",
                type(exc).__name__,
            )
    except Exception as exc:
        # Section 9: never refuse to start because the grid/network is down.
        # Do not print a driver message: it may contain connection metadata.
        service.database_connected = False
        logger.error(
            "Supabase connection/schema unavailable at startup (%s). "
            "Running in degraded mode; only previously validated motor "
            "identities may use RAM store-and-forward.",
            type(exc).__name__,
        )
    yield
    await repository.close()


app = FastAPI(
    title="Sigmo V2 — MCSA Predictive Maintenance Backend",
    version="2.0.0",
    lifespan=lifespan,
)

# Central authorization: device/server routes use scoped API keys; every
# protected human-user route uses a server-validated Supabase Bearer session
# plus a DB-backed role. Registered BEFORE CORS (Starlette: last added =
# outermost) so CORS wraps 401/403/503 responses as well.
app.add_middleware(BaseHTTPMiddleware, dispatch=enforce_api_key)

# CORS: production is locked to the deployed frontend origin. Bearer headers
# are explicit and no cookie credentials are used, so allow_credentials stays
# false.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(API.cors_allow_origins),
    allow_methods=list(API.cors_allow_methods),
    allow_headers=list(API.cors_allow_headers),
    allow_credentials=False,
)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.post("/api/v2/telemetry", response_model=FrameAck)
async def ingest_telemetry(frame: TelemetryFrame, request: Request) -> FrameAck:
    """Accept one bound raw three-phase frame from an ESP32 node.

    Before any sample reaches an accumulator, the server validates that the
    per-device API credential is bound to the payload's exact ``device_id``
    and ``motor_id``. The frame then passes the TelemetryFrame contract
    (length, sampling rate, finiteness) and — when a 32,768-sample window
    completes — the full DSP, anomaly-gate, classifier and strict four-signal
    confirmation chain.
    """
    principal = require_machine_principal(request)
    binding_error = device_binding_error(
        principal,
        device_id=frame.device_id,
        motor_id=frame.motor_id,
    )
    if binding_error is not None:
        code, message = binding_error
        raise HTTPException(
            status_code=403,
            detail={"code": code, "message": message},
        )
    try:
        fill, analysis = await service.ingest(frame)
    except ValueError:
        raise
    except Exception as exc:
        logger.error(
            "Ingestion failure for motor %s (%s)",
            frame.motor_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500, detail="Ingestion failed."
        ) from None
    return FrameAck(
        accepted=True,
        motor_id=frame.motor_id,
        sequence=frame.sequence,
        window_fill_percent=fill,
        window_analyzed=analysis is not None,
        analysis=analysis,
    )


@app.get("/api/v2/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    database = await service.check_database_health()
    return HealthResponse(
        service="sigmo-v2-backend",
        release_marker="admin-key-alignment-v1",
        database_configured=database.configured,
        database_connected=database.connected,
        database_status=database.status,  # type: ignore[arg-type]
        database_error_code=database.error_code,
        offline_buffer_depth=service.offline_buffer_depth,
        offline_buffer_buffered_total=service.offline_buffer_buffered_total,
        offline_buffer_flushed_total=service.offline_buffer_flushed_total,
        offline_buffer_evicted_total=service.offline_buffer_evicted_total,
        offline_buffer_permanent_drops_total=(
            service.offline_buffer_permanent_drops_total
        ),
        motors_streaming=service.motors_streaming,
    )


@app.get("/api/v2/motors", response_model=MotorsOverviewPayload)
async def motors_overview() -> MotorsOverviewPayload:
    """Live per-motor summary list for the dashboard status grid.

    One motor entry per asset with telemetry (live verdict union
    persisted Supabase row, freshest wins): gating status, health
    index, Stage 1-4 and the persisted v6c verdict. Read-only, no
    per-motor RUL reads (the Stage engine alone drives the list).
    """
    try:
        return await service.motors_overview()
    except Exception as exc:
        logger.error("Motors overview failure (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500, detail="Motors overview failed."
        ) from None


@app.get("/api/v2/motors/{motor_id}/assessment", response_model=MotorAssessment)
async def motor_assessment(motor_id: str) -> MotorAssessment:
    """Complete per-motor status in one structured JSON response.

    Phase 4 comprehensive contract for the Replit dashboard: physical
    snapshot (latest steady-state window), the ACTIVE v6c dominant-fault
    verdict with full 13-class probabilities and temporal aggregation,
    and the deterministic Section 14 RUL estimate. Freshness precedence:
    the live in-RAM verdict of the latest analyzed window when this
    service has seen the motor, otherwise the latest persisted Supabase
    row. Raises 404 when the motor has no telemetry at all and 422 on
    invalid motor identifiers (ValueError handler).
    """
    try:
        return await service.assessment(motor_id)
    except ValueError as exc:
        if "No telemetry recorded" in str(exc):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise
    except Exception as exc:
        logger.error(
            "Assessment failure for motor %s (%s)",
            motor_id,
            type(exc).__name__,
        )
        raise HTTPException(status_code=500, detail="Assessment failed.") from None


@app.get("/api/v2/motors/{motor_id}/history", response_model=TrendsPayload)
async def motor_history(
    motor_id: str,
    hours: int = Query(168, ge=1, le=720),
    limit: int = Query(500, ge=1, le=2000),
) -> TrendsPayload:
    """Per-motor steady-state window history (Analytics trends source).

    The newest non-inrush telemetry windows of the last ``hours`` hours
    (default 168 = 7 days), capped at ``limit`` rows, returned
    oldest-first. Each point carries the Section 14.5 health index,
    worst-phase power-quality features (THD, unbalance, crest, rotor
    sideband) and the persisted v6c verdict. Raises 404 when the motor
    has no telemetry at all; an empty ``points`` list means the motor
    has telemetry, just none inside the requested window (honest
    absence, never fabricated rows).
    """
    try:
        return await service.telemetry_history(
            motor_id, hours=hours, limit=limit
        )
    except ValueError as exc:
        if "No telemetry recorded" in str(exc):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise
    except Exception as exc:
        logger.error(
            "History failure for motor %s (%s)",
            motor_id,
            type(exc).__name__,
        )
        raise HTTPException(status_code=500, detail="History read failed.") from None


@app.get("/api/v2/faults", response_model=FaultLogsPayload)
async def faults(
    motor_id: str | None = Query(None),
    limit: int = Query(200, ge=1, le=1000),
) -> FaultLogsPayload:
    """Fault episode history (Section 10 permanent retention).

    Newest fault log rows first — all motors, or one motor when
    ``motor_id`` is given. Each row carries the exact taxonomy code,
    urgency stage, the four Section 11.6 anti-false-positive signals
    (with the database-computed four_signal_confirmed) and the
    quantitative spectral evidence of the detection window. Fault rows
    are written by the ingestion path when a NEW fault episode starts
    (episode dedup on the taxonomy code).
    """
    try:
        return await service.fault_logs(motor_id, limit)
    except Exception as exc:
        logger.error("Fault logs read failure (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Fault logs read failed.") from None


@app.get("/api/v2/alerts", response_model=AlertsPayload)
async def alerts(include_dismissed: bool = False) -> AlertsPayload:
    """Live plant alerts (GET /api/v2/alerts) — derived on read.

    An alert exists while a motor's newest window shows Stage >= 2 or
    an active fault verdict. Dismissed alerts are hidden while their
    condition persists (dismissals auto-expire when it clears). The
    immutable audit trail stays in fault_logs (Section 10).
    """
    try:
        return await service.alerts(include_dismissed=include_dismissed)
    except Exception as exc:
        logger.error("Alerts derivation failure (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Alerts read failed.") from None


@app.delete("/api/v2/alerts/{alert_id}", response_model=AlertDismissalResult)
async def dismiss_alert(alert_id: str, request: Request) -> AlertDismissalResult:
    """Dismiss one live alert with an atomic, durable actor audit row."""
    principal = require_principal(request)
    try:
        affected, unknown = await service.dismiss_alerts(
            [alert_id],
            actor_user_id=principal.user_id,
            actor_role=principal.role,
            actor_email=principal.email,
            request_id=_request_id(request),
        )
    except Exception as exc:
        logger.warning(
            "Alert dismiss failure for %s (%s)", alert_id, type(exc).__name__
        )
        raise HTTPException(
            status_code=503,
            detail="Alert management is temporarily unavailable "
            "(persistence store unreachable). Try again shortly.",
        ) from exc
    if not affected:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown alert id {alert_id!r} — it matches no "
            "currently live condition.",
        )
    return AlertDismissalResult(
        requested=1, affected=affected, unknown=unknown
    )


@app.post("/api/v2/alerts/dismiss", response_model=AlertDismissalResult)
async def dismiss_alerts_bulk(
    body: AlertDismissRequest,
    request: Request,
) -> AlertDismissalResult:
    """Dismiss live alerts and atomically append actor audit rows."""
    principal = require_principal(request)
    try:
        affected, unknown = await service.dismiss_alerts(
            body.alert_ids,
            actor_user_id=principal.user_id,
            actor_role=principal.role,
            actor_email=principal.email,
            request_id=_request_id(request),
        )
    except Exception as exc:
        logger.warning("Bulk alert dismiss failure (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Alert management is temporarily unavailable "
            "(persistence store unreachable). Try again shortly.",
        ) from exc
    return AlertDismissalResult(
        requested=len(body.alert_ids), affected=affected, unknown=unknown
    )


@app.post("/api/v2/alerts/restore", response_model=AlertDismissalResult)
async def restore_alerts_bulk(
    body: AlertDismissRequest,
    request: Request,
) -> AlertDismissalResult:
    """Restore alerts and atomically append actor/outcome audit rows."""
    principal = require_principal(request)
    try:
        affected, unknown = await service.restore_alerts(
            body.alert_ids,
            actor_user_id=principal.user_id,
            actor_role=principal.role,
            actor_email=principal.email,
            request_id=_request_id(request),
        )
    except Exception as exc:
        logger.warning("Alert restore failure (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Alert management is temporarily unavailable "
            "(persistence store unreachable). Try again shortly.",
        ) from exc
    return AlertDismissalResult(
        requested=len(body.alert_ids), affected=affected, unknown=unknown
    )


@app.post("/api/v2/ai/explain", response_model=AIExplainResponse)
async def ai_explain(request: AIExplainRequest) -> AIExplainResponse:
    """Real-LLM technician analysis of one motor (Amharic + English).

    Feeds the ACTUAL V2 evidence to the configured LLM provider
    (OPENAI_API_KEY / DEEPSEEK_API_KEY / GEMINI_API_KEY — never a graph
    image, never invented numbers): latest steady-state window, recent
    window history, the ACTIVE v6c verdict with probabilities and
    temporal aggregation, the deterministic stage and Section 14 RUL,
    the registered nameplate specs and the system's own Amharic repair
    protocol as grounding. The model must answer as an expert
    industrial motor technician: root cause tied to the measured
    values, then step-by-step actions, in Amharic AND English.
    """
    import time as _time

    motor_id = request.motor_id
    try:
        assessment = await service.assessment(motor_id)
        history = await service.telemetry_history(
            motor_id, hours=168, limit=8
        )
    except ValueError as exc:
        if "No telemetry recorded" in str(exc):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise
    except Exception as exc:
        logger.error(
            "AI explain context failure for motor %s (%s)",
            motor_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500, detail="AI explanation context failed."
        ) from None

    asset: dict | None = None
    try:
        asset = await repository.get_motor_asset(motor_id)
    except Exception:
        asset = None  # nameplate specs are enrichment, never blocking

    fa = assessment.fault_assessment
    snap = assessment.snapshot
    predicted = fa.dominant_fault if fa is not None else None
    # Same scoring rule as the overview / executive surfaces: the
    # operator health score carries the stage/verdict penalty, so the
    # LLM never sees "100% health" next to a Stage 2 fault verdict.
    ai_stage = classify_stage(
        zscore_max=(
            float(snap.zscore_max) if snap is not None else 0.0
        ),
        gating_status=(
            str(snap.status) if snap is not None else "HEALTHY"
        ),
        predicted_class=(
            str(predicted) if predicted is not None else None
        ),
        rul_days_numeric=None,
        rul_status=(
            assessment.rul.rul_status if assessment.rul else None
        ),
    )
    context: dict[str, object] = {
        "motor": {
            "motor_id": motor_id,
            "nameplate_kw": asset.get("nameplate_kw") if asset else None,
            "rated_rpm": asset.get("rated_rpm") if asset else None,
            "drive_type": asset.get("drive_type") if asset else None,
            "mcc_panel_id": asset.get("mcc_panel_id") if asset else None,
        },
        "current_window": {
            **(
                {
                    "recorded_at": snap.recorded_at.isoformat(),
                    "gate_status": snap.status,
                    "fundamental_hz": snap.fundamental_hz,
                    "rms_a": snap.rms_a,
                    "rms_b": snap.rms_b,
                    "rms_c": snap.rms_c,
                    "thd_percent_max": snap.thd_percent_max,
                    "current_unbalance_percent": (
                        snap.current_unbalance_percent
                    ),
                    "crest_factor_max": snap.crest_factor_max,
                    "rotor_sideband_db_max": snap.rotor_sideband_db_max,
                    "zscore_max_sigma": snap.zscore_max,
                    "health_percent": assessed_health_percent(
                        float(snap.zscore_max),
                        stage=ai_stage.stage,
                        predicted_class=predicted,
                    ),
                    "stage": ai_stage.stage,
                    "stage_label": ai_stage.label,
                }
                if snap is not None
                else {}
            ),
            "verdict_13class": predicted,
            "verdict_confidence": fa.confidence if fa else None,
            "verdict_probabilities_top5": (
                dict(
                    sorted(fa.probabilities.items(), key=lambda kv: -kv[1])[:5]
                )
                if fa
                else {}
            ),
            "temporal_aggregation": fa.temporal_aggregation if fa else None,
        },
        "rul": {
            "rul_days_estimate": assessment.rul.rul_days_estimate
            if assessment.rul
            else None,
            "rul_status": assessment.rul.rul_status if assessment.rul else None,
        },
        "recent_windows": [
            {
                "recorded_at": p.recorded_at.isoformat(),
                "gate_status": p.status,
                "verdict_13class": p.predicted_class,
                "health_percent": p.health_percent,
                "thd_percent_max": p.thd_percent_max,
                "current_unbalance_percent": p.unbalance_percent,
                "crest_factor_max": p.crest_factor_max,
                "rotor_sideband_db_max": p.rotor_sideband_db_max,
            }
            for p in history.points[-8:]
        ],
        "reference_limits": {
            "thd_percent_max_ieee519": 5.0,
            "current_unbalance_percent_max": 2.0,
            "crest_factor_healthy_band": [1.40, 1.45],
        },
    }
    if predicted is not None:
        context["system_reference_protocol_amharic"] = (
            AMHARIC_PROTOCOLS.get(predicted, "")
        )

    started = _time.monotonic()
    try:
        result = await ai_client.generate_explanation(context)
    except AIProviderNotConfigured:
        raise HTTPException(
            status_code=503, detail="AI provider is not configured."
        ) from None
    except AIExplanationError as exc:
        logger.warning(
            "AI explanation failed for %s (%s)", motor_id, type(exc).__name__
        )
        raise HTTPException(
            status_code=502, detail="AI explanation provider failed."
        ) from None
    elapsed_ms = int((_time.monotonic() - started) * 1000)

    return AIExplainResponse(
        motor_id=motor_id,
        provider=result["provider"],
        model=result["model"],
        generated_at=datetime.now(timezone.utc),
        analysis_am=result["analysis_am"],
        analysis_en=result["analysis_en"],
        elapsed_ms=elapsed_ms,
        data_context=context,
    )


@app.get("/api/v2/models/active")
async def active_model() -> dict[str, str | None]:
    """ACTIVE classifier metadata (registry version + load state)."""
    return {
        "model_version": service.model_version,
        "source": "models/registry.json" if service.model_version else None,
    }


@app.get("/api/v2/views/executive", response_model=ExecutiveViewPayload)
async def executive_view() -> ExecutiveViewPayload:
    """Section 6.a Executive payload — strictly isolated from the
    Technician view. One structured JSON with the exact rulebook fields;
    financial figures come exclusively from customer-configured rates
    (unconfigured rates surface as explicit statuses, never invented
    numbers)."""
    try:
        return await service.executive_view()
    except ValueError:
        raise
    except Exception as exc:
        logger.error("Executive view failure (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500, detail="Executive view failed."
        ) from None


@app.get(
    "/api/v2/views/technician/{motor_id}",
    response_model=TechnicianViewPayload,
)
async def technician_view(motor_id: str) -> TechnicianViewPayload:
    """Section 6.b Technician payload — strictly isolated from the
    Executive view. Amharic repair protocol, spectral evidence, and the
    Stage 1-4 urgency verdict for one motor. 404 for unknown motors."""
    try:
        return await service.technician_view(motor_id)
    except ValueError as exc:
        if "No telemetry recorded" in str(exc):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise
    except Exception as exc:
        logger.error(
            "Technician view failure for motor %s (%s)",
            motor_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500, detail="Technician view failed."
        ) from None


@app.put("/api/v2/admin/motor-assets/{motor_id}")
async def register_motor_asset(
    motor_id: str, asset: MotorAssetRegistration
) -> dict[str, str]:
    """Commissioning entry: register or update one motor's physical
    asset record (Section 6.b data source). Admin surface — run during
    commissioning with the real nameplate/MCC data."""
    try:
        await repository.upsert_motor_asset(
            {"motor_id": motor_id, **asset.model_dump()}
        )
    except ValueError:
        raise
    except Exception as exc:
        raise _database_unavailable("motor asset upsert", exc) from None
    return {"motor_id": motor_id, "status": "registered"}


@app.get("/api/v2/admin/motor-assets")
async def list_motor_assets() -> list[dict]:
    """All registered motor assets (commissioning audit)."""
    try:
        return await repository.list_motor_assets()
    except Exception as exc:
        raise _database_unavailable("motor asset list", exc) from None


@app.delete("/api/v2/admin/motor-assets/{motor_id}")
async def delete_motor_asset(motor_id: str) -> dict[str, str]:
    """Decommissioning: remove one motor's asset record (admin surface).

    Audit-safe: refuses with 409 when the motor has telemetry or fault
    history — the Section 10 audit trail is immutable and must never
    be orphaned. 404 for an unknown motor_id.
    """
    try:
        outcome = await repository.delete_motor_asset(motor_id)
    except ValueError:
        raise
    except Exception as exc:
        raise _database_unavailable("motor asset delete", exc) from None
    if outcome == "has_history":
        raise HTTPException(
            status_code=409,
            detail=(
                "Motor has telemetry or fault history — the audit "
                "trail is immutable, so this asset cannot be deleted."
            ),
        )
    if outcome == "not_found":
        raise HTTPException(
            status_code=404, detail=f"Unknown motor_id: {motor_id}"
        )
    return {"motor_id": motor_id, "status": "deleted"}


@app.get("/api/v2/admin/plant-config")
async def get_plant_config() -> dict[str, dict]:
    """Configured business rates (Section 6.a financial basis)."""
    try:
        return await repository.get_plant_config()
    except Exception as exc:
        raise _database_unavailable("plant config read", exc) from None


@app.put("/api/v2/admin/plant-config/{key}")
async def set_plant_config(
    key: str, entry: PlantConfigEntry
) -> dict[str, str]:
    """Set one business rate (e.g. energy_tariff_etb_per_kwh,
    default_downtime_cost_etb_per_hour, plant_power_factor,
    operating_hours_per_month). Customer-entered values only."""
    try:
        await repository.set_plant_config(
            key, entry.value, entry.unit, entry.description
        )
    except Exception as exc:
        raise _database_unavailable("plant config write", exc) from None
    return {"key": key, "status": "configured", "value": str(entry.value)}


@app.post("/api/v2/maintenance/retention-cleanup")
async def retention_cleanup() -> dict[str, int]:
    """Manually trigger the 90-day healthy-telemetry cleanup (Section 10).
    In production this is also wired to a scheduled Supabase cron job."""
    try:
        removed = await repository.run_retention_cleanup()
    except Exception as exc:
        raise _database_unavailable("retention cleanup", exc) from None
    return {"rows_removed": removed}


@app.post("/api/v2/invitations")
async def invite_technician(
    invite: InviteTechnicianRequest, request: Request
) -> dict:
    """In-app technician invitation (admin-gated; see backend/api/
    invitations.py). Sends the Supabase invite email server-side and
    assigns the fail-closed default Technician role. The service-role
    key never leaves this process.
    """
    try:
        email = invitations_api.normalize_email(invite.email)
        invitations_api.ensure_configured()
        principal = require_principal(request)
        # Supabase session validation and DB Admin authorization already ran
        # in the central middleware. Never re-trust a browser claim here.
        caller_id = principal.user_id
        # Pre-check: an existing UNCONFIRMED user means Supabase will
        # re-send their invitation (200) — surfaced honestly as "resent".
        # A CONFIRMED user never reaches here (Supabase 409s first).
        preexisting_id = await repository.auth_user_id_for_email(email)
        result = await invitations_api.send_invite(email)
        user_id = result.get("id") or preexisting_id or (
            await repository.auth_user_id_for_email(email)
        )
        effective_role = None
        if user_id:
            effective_role = await repository.assign_role_if_absent(
                str(user_id), invitations_api.DEFAULT_ROLE
            )
        logger.info(
            "Invitation sent: email=%s by admin=%s role=%s",
            email, principal.email or caller_id, effective_role,
        )
        return {
            "status": "resent" if preexisting_id else "invited",
            "email": email,
            "user_id": user_id,
            "role": effective_role or invitations_api.DEFAULT_ROLE,
        }
    except invitations_api.InviteError as exc:
        raise HTTPException(
            status_code=exc.status,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.error("Invitation failure (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail={"code": "internal_error", "message": "Invitation failed."},
        ) from None
