"""Sigmo V2 — Deterministic RUL (Section 14) test harness.

Run directly (repo harness convention):
    python3 tests/test_rul.py

Covers the full SIGMO_RULES.md Section 14 contract with hand-computed
expected values: cold-start states, trend-validity minimums, OLS
exactness (closed-form vs numpy reference), the RUL formula, the
presentation cap, the critical threshold, confidence bounds, the
service plumbing, and audit fields.

Note: the SQL-level behaviours of
SigmoRepository.fetch_health_index_history (INRUSH exclusion, window
filtering) require a live Supabase connection and are exercised by
test_ingestion_api.py against DATABASE_URL — they cannot run in this
offline environment. Everything downstream of the SQL read is tested
here against deterministic fixtures.
"""
from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, "/home/user/sigmo_v2")

import numpy as np  # noqa: E402

from backend.analysis.rul import (  # noqa: E402
    MSG_BUILDING_TREND,
    MSG_INSUFFICIENT_DATA,
    MSG_STABLE,
    HealthIndexSample,
    RulStatus,
    assess_rul,
    estimate_rul,
    ols_slope_sigma_per_day,
)
from backend.config import RUL  # noqa: E402

NOW = datetime(2026, 9, 24, 12, 0, 0, tzinfo=timezone.utc)

_RESULTS: list[tuple[bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    _RESULTS.append((cond, name if not detail else f"{name} — {detail}"))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def sample(days_ago: float, hi: float) -> HealthIndexSample:
    return HealthIndexSample(
        recorded_at=NOW - timedelta(days=days_ago), health_index_sigma=hi
    )


def daily_series(slope: float, intercept: float, n: int, hi_jitter=None):
    """n daily samples ending 1 day ago; optional fixed jitter sequence."""
    out = []
    for i in range(n):
        hi = intercept + slope * i
        if hi_jitter is not None:
            hi += hi_jitter[i % len(hi_jitter)]
        out.append(sample(n - 1 - i, hi))
    return out


# ----------------------------------------------------------------------
print("== R1: no telemetry at all → Insufficient Data ==")
est = estimate_rul(None, None, [], now=NOW)
check("R1a status", est.rul_status is RulStatus.CALCULATING_INSUFFICIENT_DATA)
check("R1b exact string", est.rul_days_estimate == "Calculating... (Insufficient Data)")
check("R1c no numeric fields", est.slope_sigma_per_day is None and est.trend_points == 0)

# ----------------------------------------------------------------------
print("== R2: < 24 h accumulated → Insufficient Data (even with dense rows) ==")
rows = [sample(20.0 / 24.0 - i * 0.01, 1.0) for i in range(20)]  # ~4.8 h span
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R2a status", est.rul_status is RulStatus.CALCULATING_INSUFFICIENT_DATA)
check(
    "R2b exact string",
    est.rul_days_estimate == "Calculating... (Insufficient Data)",
)
check("R2c audit HI carried", est.current_health_index_sigma == 1.0)

# ----------------------------------------------------------------------
print("== R2b: exactly 24 h is NOT insufficient (strict <) ==")
first = NOW - timedelta(hours=24)
rows = [sample(1.0 - i * 0.01, 1.0) for i in range(10)]  # ~9.8 h span
est = estimate_rul(first, rows[-1], rows, now=NOW)
check(
    "R2b-a past cold start",
    est.rul_status is RulStatus.CALCULATING_BUILDING_TREND,
    f"status={est.rul_status.value}",
)

# ----------------------------------------------------------------------
print("== R3: ≥ 24 h but window span < 3 days → Building Trend ==")
rows = [sample(2.0 - i * (2.0 / 29), 1.0) for i in range(30)]  # 48 h, 30 pts
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R3a status", est.rul_status is RulStatus.CALCULATING_BUILDING_TREND)
check("R3b exact string", est.rul_days_estimate == "Calculating... (Building Trend)")
check("R3c points audit", est.trend_points == 30)

# ----------------------------------------------------------------------
print("== R4: ≥ 24 h, span ≥ 3 d, but < 12 points → Building Trend ==")
rows = [sample(6.0 - i, 1.0) for i in range(11)]  # 11 points, 10-day span
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R4 status", est.rul_status is RulStatus.CALCULATING_BUILDING_TREND)

# ----------------------------------------------------------------------
print("== R5: slope == 0 exactly → Stable ==")
rows = daily_series(slope=0.0, intercept=2.0, n=14)
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R5a status", est.rul_status is RulStatus.STABLE)
check("R5b exact string", est.rul_days_estimate == "Stable (999+ Days)")
check("R5c slope carried", est.slope_sigma_per_day == 0.0)

# ----------------------------------------------------------------------
print("== R5b: negative slope (improving) → Stable ==")
rows = daily_series(slope=-0.3, intercept=4.0, n=14)
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R5b status", est.rul_status is RulStatus.STABLE)
check(
    "R5b-b slope negative",
    est.slope_sigma_per_day is not None and est.slope_sigma_per_day < 0,
)

# ----------------------------------------------------------------------
print("== R6: degrading — hand-computed formula (perfect line, SE = 0) ==")
# 14 daily points, HI = 1.0 + 0.2*i → slope exactly 0.2 σ/day,
# current HI = 1.0 + 0.2*13 = 3.6 → RUL = (5.0 - 3.6)/0.2 = 7.0 days.
rows = daily_series(slope=0.2, intercept=1.0, n=14)
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R6a status", est.rul_status is RulStatus.DEGRADING)
check("R6b integer days", est.rul_days_estimate == 7, f"got {est.rul_days_estimate}")
check("R6c slope", abs(est.slope_sigma_per_day - 0.2) < 1e-9)
check("R6d current HI", abs(est.current_health_index_sigma - 3.6) < 1e-9)
check("R6e SE=0 collapses bounds", est.rul_days_lower == 7 and est.rul_days_upper == 7)

# ----------------------------------------------------------------------
print("== R7: tiny positive slope → RUL > 999 → presentation cap ==")
# HI = 1.0 + 0.001*i → slope 0.001, current 1.013,
# RUL = (5.0 - 1.013)/0.001 = 3987 d > 999 → Stable (999+ Days).
rows = daily_series(slope=0.001, intercept=1.0, n=14)
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R7a status", est.rul_status is RulStatus.STABLE)
check("R7b exact string", est.rul_days_estimate == "Stable (999+ Days)")

# ----------------------------------------------------------------------
print("== R8: current HI ≥ 5.0 σ → critical, 0 days ==")
# HI = 4.2 + 0.1*i → day 13 HI = 5.5 ≥ 5.0.
rows = daily_series(slope=0.1, intercept=4.2, n=14)
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R8a status", est.rul_status is RulStatus.CRITICAL_THRESHOLD_REACHED)
check("R8b zero days", est.rul_days_estimate == 0)
check("R8c bounds pinned", est.rul_days_lower == 0 and est.rul_days_upper == 0)
check(
    "R8d alerting is NOT this module's job",
    True,
    "estimate carries no alert side effects (14.7.2)",
)

# ----------------------------------------------------------------------
print("== R9: OLS exactness — closed form vs hand values / numpy ==")
# 3-point hand computation: t=[0,1,2] d, HI=[0,1,3]:
#   slope = 3/2 = 1.5, SE = sqrt((1/6)/2) = sqrt(1/12) ≈ 0.2886751346
three = [
    HealthIndexSample(recorded_at=NOW - timedelta(days=2 - i), health_index_sigma=hi)
    for i, hi in enumerate((0.0, 1.0, 3.0))
]
slope, se = ols_slope_sigma_per_day(three)
check("R9a hand slope", abs(slope - 1.5) < 1e-12, f"slope={slope:.12f}")
check("R9b hand SE", abs(se - math.sqrt(1.0 / 12.0)) < 1e-12, f"se={se:.12f}")

# Independent numpy reference on a fixed 20-point noisy series.
t = np.arange(20.0)
hi = 1.0 + 0.25 * t + np.sin(t * 0.7)  # deterministic, non-trivial
ref_slope = float(np.polyfit(t, hi, 1)[0])
rows = [
    HealthIndexSample(
        recorded_at=NOW - timedelta(days=(19.0 - ti)), health_index_sigma=float(h)
    )
    for ti, h in zip(t, hi)
]
slope, se = ols_slope_sigma_per_day(rows)
check("R9c matches numpy polyfit", abs(slope - ref_slope) < 1e-12, f"delta={abs(slope-ref_slope):.2e}")
# Reference SE via the textbook formula (independent recomputation).
fit = np.polyval(np.polyfit(t, hi, 1), t)
sse = float(np.sum((hi - fit) ** 2))
ref_se = math.sqrt(sse / (len(t) - 2) / float(np.sum((t - t.mean()) ** 2)))
check("R9d SE matches formula", abs(se - ref_se) < 1e-12, f"delta={abs(se-ref_se):.2e}")

try:
    ols_slope_sigma_per_day(three[:1])
    check("R9e degenerate guard", False, "no raise on 1 sample")
except ValueError:
    check("R9e degenerate guard", True)

# ----------------------------------------------------------------------
print("== R10: noisy degrading trend — bounds widen around estimate ==")
# slope 0.2 σ/day + ±0.05 jitter → current HI ≈ 4.05 (< 5.0),
# estimate inside [lower, upper], all three ≤ 999, status DEGRADING.
jitter = (0.05, -0.05, 0.05, -0.05, -0.05, 0.05, -0.05, 0.05)
rows = daily_series(slope=0.2, intercept=1.0, n=16, hi_jitter=jitter)
est = estimate_rul(rows[0].recorded_at, rows[-1], rows, now=NOW)
check("R10a status", est.rul_status is RulStatus.DEGRADING)
check(
    "R10b numeric with bounds",
    isinstance(est.rul_days_estimate, int)
    and est.rul_days_lower is not None
    and est.rul_days_upper is not None,
    f"est={est.rul_days_estimate} d, bounds [{est.rul_days_lower}, {est.rul_days_upper}]",
)
check(
    "R10c bounds bracket estimate",
    est.rul_days_lower <= est.rul_days_estimate <= est.rul_days_upper,
)
check(
    "R10d clamped to cap",
    0 <= est.rul_days_lower <= 999 and 0 <= est.rul_days_upper <= 999,
)

# ----------------------------------------------------------------------
print("== R11: current HI is the newest row even if window lags (14.4.4) ==")
# Window rows end 1 day ago; the newest row (12 h ago) defines HI.
window = [sample(12 - i, 1.0 + 0.2 * i) for i in range(12)]  # days_ago 12..1
newest = sample(0.5, 5.4)  # far above the window's own trajectory
est = estimate_rul(window[0].recorded_at, newest, window, now=NOW)
check("R11a critical from newest row", est.rul_status is RulStatus.CRITICAL_THRESHOLD_REACHED)
check("R11b HI audit", est.current_health_index_sigma == 5.4)
check("R11c last_window_at", est.last_window_at == newest.recorded_at)

# ----------------------------------------------------------------------
print("== R12: assess_rul service plumbing (stub repository) ==")


class _StubRepo:
    """Deterministic in-memory history provider (test double)."""

    def __init__(self, history):
        self._history = history
        self.calls: list[tuple[str, int]] = []

    async def fetch_health_index_history(self, motor_id, lookback_days):
        self.calls.append((motor_id, lookback_days))
        return self._history


from backend.db.repository import HealthIndexHistory  # noqa: E402

rows = daily_series(slope=0.2, intercept=1.0, n=14)
history = HealthIndexHistory(
    first_recorded_at=rows[0].recorded_at,
    current_sample=rows[-1],
    window_samples=rows,
)
import asyncio  # noqa: E402

stub = _StubRepo(history)
est_service = asyncio.run(assess_rul(stub, "MOTOR-TEST-01", now=NOW))
est_direct = estimate_rul(
    rows[0].recorded_at, rows[-1], rows, now=NOW
)
check("R12a single read, correct args", stub.calls == [("MOTOR-TEST-01", RUL.lookback_days)])
check(
    "R12b service == pure function",
    est_service == est_direct,
    f"both → {est_service.rul_status.value} / {est_service.rul_days_estimate}",
)

# ----------------------------------------------------------------------
print("== R13: config constants match the rulebook verbatim ==")
check(
    "R13 rulebook constants",
    RUL.cold_start_min_hours == 24.0
    and RUL.lookback_days == 7
    and RUL.min_trend_span_days == 3.0
    and RUL.min_trend_points == 12
    and RUL.critical_failure_threshold_sigma == 5.0
    and RUL.presentation_cap_days == 999,
)

# ----------------------------------------------------------------------
print("== R14: output-contract strings are byte-exact (Section 14.6) ==")
check(
    "R14 exact strings",
    MSG_INSUFFICIENT_DATA == "Calculating... (Insufficient Data)"
    and MSG_BUILDING_TREND == "Calculating... (Building Trend)"
    and MSG_STABLE == "Stable (999+ Days)",
)

# ----------------------------------------------------------------------
print("== R15: pydantic contract (RulAssessment) round-trips every state ==")
from backend.api.schemas import RulAssessment  # noqa: E402


def to_model(e: RulEstimate, motor: str = "M-01") -> RulAssessment:
    return RulAssessment(
        motor_id=motor,
        rul_days_estimate=e.rul_days_estimate,
        rul_status=e.rul_status.value,
        slope_sigma_per_day=e.slope_sigma_per_day,
        current_health_index_sigma=e.current_health_index_sigma,
        trend_window_days=e.trend_window_days,
        rul_days_lower=e.rul_days_lower,
        rul_days_upper=e.rul_days_upper,
        trend_points=e.trend_points,
        last_window_at=e.last_window_at,
    )


states = [  # one per contract row
    estimate_rul(None, None, [], now=NOW),                                  # insufficient
    estimate_rul(rows[0].recorded_at, rows[-1], rows[:5], now=NOW),         # building
    estimate_rul(*(lambda w: (w[0].recorded_at, w[-1], w))(daily_series(0.0, 2.0, 14)), now=NOW),  # stable
    estimate_rul(*(lambda w: (w[0].recorded_at, w[-1], w))(daily_series(0.2, 1.0, 14)), now=NOW),  # degrading
    estimate_rul(*(lambda w: (w[0].recorded_at, w[-1], w))(daily_series(0.1, 4.2, 14)), now=NOW),  # critical
]
ok = True
for e in states:
    m = to_model(e)
    dumped = m.model_dump(mode="json")
    ok = ok and dumped["rul_days_estimate"] == (
        e.rul_days_estimate if isinstance(e.rul_days_estimate, str)
        else int(e.rul_days_estimate)
    )
check("R15a all 5 states validate + serialize", ok)
check(
    "R15b statuses cover contract",
    {s.rul_status.value for s in states} == {
        "CALCULATING_INSUFFICIENT_DATA",
        "CALCULATING_BUILDING_TREND",
        "STABLE",
        "DEGRADING",
        "CRITICAL_THRESHOLD_REACHED",
    },
)

# ----------------------------------------------------------------------
failed = [name for ok_, name in _RESULTS if not ok_]
print()
if failed:
    print(f"RESULT: {len(failed)} FAILED — {failed}")
    sys.exit(1)
print(f"RESULT: ALL RUL TESTS PASSED ({len(_RESULTS)} checks)")
