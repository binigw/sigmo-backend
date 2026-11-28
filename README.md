# Sigmo V2 — MCSA Predictive Maintenance Backend

Production FastAPI service for the Sigmo V2 motor-condition-monitoring
system (MCSA — Motor Current Signature Analysis), carrying the ACTIVE
classifier bundle **v6.20260925.045900** (13-class fault taxonomy, accuracy
0.8995 / macro-F1 0.8475 held-out).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v2/telemetry` | ESP32 raw three-phase frame ingestion (32,768-sample windows) |
| GET | `/api/v2/health` | Liveness + DB connectivity + offline buffer depth |
| GET | `/api/v2/motors/{motor_id}/assessment` | Comprehensive per-motor payload (snapshot + verdict + Section 14 RUL) |
| GET | `/api/v2/views/executive` | Executive payload: plant health index, ETB risk exposure, RUL window, stage counts, energy penalty, directive |
| GET | `/api/v2/views/technician/{motor_id}` | Technician payload: MCC location, nameplate specs, exact fault taxonomy code, spectral evidence, Amharic repair protocol, tools & spares, Stage 1–4 urgency |
| GET | `/api/v2/models/active` | ACTIVE classifier version |
| PUT | `/api/v2/admin/motor-assets/{motor_id}` | Commissioning asset-registry entry |
| GET | `/api/v2/admin/motor-assets` | Registered assets |
| GET/PUT | `/api/v2/admin/plant-config/{key}` | Business rates (ETB tariff, downtime cost, PF, hours) |
| POST | `/api/v2/maintenance/retention-cleanup` | 90-day healthy-telemetry cleanup |

## Deployment

The repository is directly buildable:

- **Docker** (any builder): `docker build .` — the Dockerfile installs
  runtime dependencies, copies the code, and fetches the two large
  model artifacts (UBJSON booster + ISO gate) from this repository's
  pinned revision.
- **Hugging Face Space**: use as a Docker-SDK Space (requires HF PRO on
  current policy; `app_port: 7860`).

CORS is open (`*`) by default so external frontends (e.g. Replit) can
fetch immediately; lock it down by setting `CORS_ALLOW_ORIGINS`.

## Authentication

Physical telemetry uses a scoped `X-API-Key` credential issued to the
commissioned ESP32 node. Protected human-user routes instead require a
server-validated Supabase Bearer session and the caller's database-backed
`public.user_roles` value. Admin backend routes require both the server-held
Admin key and an authorized human session; a static key alone grants nothing.
Open paths are limited to the explicitly configured public endpoints.
Authentication fails closed when the required production configuration is
absent.

## Configuration (environment / Secrets)

- `DATABASE_URL` — connection string from the **existing** SIGMO Supabase
  project. The shared session pooler on port 5432 is preferred; an existing
  transaction-pooler URI on port 6543 is also accepted because asyncpg's
  prepared-statement cache is disabled. TLS is required in code even when the
  URI omits `sslmode=require`. **Without a working URI the service runs in
  degraded store-and-forward mode** only for device/motor identities whose
  active registry state was already validated and cached (gating and ML still
  work; new/uncached identities fail closed, while persisted history, RUL, and
  admin writes require the database). The readiness endpoint performs bounded
  reconnects, reapplies the idempotent schema after recovery, and returns only
  credential-safe error codes.
- `SIGMO_API_KEYS` — comma-separated production credentials. Legacy Admin and
  dashboard entries use `key:scope`; every physical node must use
  `key:device:DEVICE_ID:MOTOR_ID`. A legacy `key:device` entry is unbound and
  telemetry is rejected fail-closed. Real values belong only in the deployment
  secret store and are never shown in documentation.
- `SIGMO_ADMIN_API_KEY` — optional additive, server-only raw Admin credential.
  On Render it is loaded alongside (not instead of) `SIGMO_API_KEYS`; Vercel
  Production must hold the same raw credential. Do not add `:admin`, commas,
  surrounding quotes, or the variable name to the value.
- `CORS_ALLOW_ORIGINS` — optional comma-separated origin allowlist.

See `DEPLOYMENT.md` for the full commissioning guide.

The full rulebook governing this service (`SIGMO_RULES.md`) is included
in this repository.
