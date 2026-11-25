"""Regression checks for SIGMO_API_KEYS parsing and secret-safe diagnostics."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.api import auth  # noqa: E402

checks = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global checks
    if not condition:
        raise AssertionError(f"[FAIL] {name}: {detail}")
    checks += 1
    print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))


def rejected(raw: str) -> str:
    try:
        auth.load_keys(raw)
    except ValueError as exc:
        return str(exc)
    raise AssertionError("configuration was unexpectedly accepted")


def run() -> None:
    auth.reset_keys()
    count = auth.load_keys(
        "  device-key:device:NODE-01:MOTOR-01, "
        "dashboard-key:DASHBOARD, admin-key:admin  "
    )
    check("K1 valid three-scope configuration", count == 3)
    check(
        "K2 scopes loaded correctly",
        auth._scope_for("device-key") == "device"
        and auth._scope_for("dashboard-key") == "dashboard"
        and auth._scope_for("admin-key") == "admin",
    )

    sentinel = "DO-NOT-LEAK-SECRET"
    message = rejected(sentinel)
    check("K3 raw key without scope rejected", "entry #1" in message)
    check("K4 malformed secret absent from diagnostics", sentinel not in message)

    check(
        "K5 semicolon-separated pairs rejected",
        "expected 'key:scope'"
        in rejected("first:device;second:dashboard"),
    )
    check(
        "K6 unsupported scope rejected",
        "scope is missing or unsupported" in rejected("first:devices"),
    )
    check(
        "K7 quoted Render value rejected",
        "scope is missing or unsupported" in rejected('"first:device"'),
    )
    check(
        "K8 duplicate key rejected",
        "duplicated" in rejected("same:device,same:dashboard"),
    )
    check(
        "K9 incomplete binding rejected",
        "expected 'key:scope'" in rejected("prefix:device:node"),
    )

    # Parsing is transactional: a malformed replacement cannot partially
    # overwrite the last valid in-process configuration.
    auth.load_keys("known-good:device")
    rejected("replacement:dashboard,bad-entry")
    check(
        "K10 malformed replacement leaves prior store intact",
        auth._scope_for("known-good") == "device"
        and auth._scope_for("replacement") is None,
    )

    auth.reset_keys()
    check("K11 empty configuration remains fail-closed", auth.load_keys("") == 0)
    check("K12 trailing comma is harmless", auth.load_keys("one:device,") == 1)
    auth.reset_keys()

    print(f"\nRESULT: ALL AUTH CONFIG TESTS PASSED ({checks} checks)")


if __name__ == "__main__":
    run()
