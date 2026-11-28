"""Regression checks for SIGMO_API_KEYS parsing and secret-safe diagnostics."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.api import auth  # noqa: E402
from backend.config import APIConfig  # noqa: E402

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

    # Cross-provider contract: Render stores "raw-secret:admin", while the
    # Vercel proxy must forward only "raw-secret" in X-API-Key. Forwarding the
    # scoped Render entry is a different credential and must fail closed.
    auth.load_keys("rotation-candidate:admin")
    check(
        "K13 raw admin credential resolves to admin scope",
        auth._scope_for("rotation-candidate") == "admin",
    )
    check(
        "K14 scoped Render entry is not a valid forwarded credential",
        auth._scope_for("rotation-candidate:admin") is None,
    )

    count = auth.load_keys(
        "device-key:device:NODE-01:MOTOR-01,dashboard-key:dashboard",
        dedicated_admin_key="  dedicated-admin  ",
    )
    check("K15 dedicated Admin key is additive", count == 3)
    check(
        "K16 dedicated raw credential resolves only as Admin",
        auth._scope_for("dedicated-admin") == "admin"
        and auth._scope_for("dedicated-admin:admin") is None,
    )

    count = auth.load_keys(
        "dedicated-admin:admin", dedicated_admin_key="dedicated-admin"
    )
    check("K17 identical legacy/dedicated Admin key is idempotent", count == 1)

    scoped_admin = "DO-NOT-LEAK-DEDICATED-SECRET:admin"
    message = ""
    try:
        auth.load_keys("known-good:dashboard", dedicated_admin_key=scoped_admin)
    except ValueError as exc:
        message = str(exc)
    check("K18 scoped dedicated value is rejected", "raw credential" in message)
    check("K19 dedicated secret absent from diagnostics", scoped_admin not in message)
    check(
        "K20 rejected dedicated replacement is transactional",
        auth._scope_for("dedicated-admin") == "admin",
    )

    conflict_message = ""
    try:
        auth.load_keys(
            "same-credential:device:NODE-01:MOTOR-01",
            dedicated_admin_key="same-credential",
        )
    except ValueError as exc:
        conflict_message = str(exc)
    check("K21 cross-scope credential conflict is rejected", "conflicts" in conflict_message)
    check(
        "K22 conflict diagnostics do not expose credential",
        "same-credential" not in conflict_message,
    )
    check(
        "K23 rejected conflict is transactional",
        auth._scope_for("dedicated-admin") == "admin",
    )

    for label, malformed in (
        ("list delimiter", "candidate,other"),
        ("double quotes", '"candidate"'),
        ("single quotes", "'candidate'"),
    ):
        malformed_message = ""
        try:
            auth.load_keys("known-good:dashboard", dedicated_admin_key=malformed)
        except ValueError as exc:
            malformed_message = str(exc)
        check(
            f"K{checks + 1} dedicated {label} rejected",
            "SIGMO_ADMIN_API_KEY invalid" in malformed_message
            and malformed not in malformed_message,
        )

    count = auth.load_keys("", dedicated_admin_key="  dedicated-only  ")
    check("K27 dedicated-only configuration loads", count == 1)
    check(
        "K28 dedicated-only credential resolves as Admin",
        auth._scope_for("dedicated-only") == "admin",
    )
    check(
        "K29 empty dedicated value preserves scoped bundle",
        auth.load_keys("dashboard-only:dashboard", dedicated_admin_key="  ") == 1
        and auth._scope_for("dashboard-only") == "dashboard",
    )
    check(
        "K30 both empty configurations fail closed",
        auth.load_keys("", dedicated_admin_key="") == 0
        and auth._scope_for("dashboard-only") is None,
    )

    previous_admin_env = os.environ.get("SIGMO_ADMIN_API_KEY")
    try:
        os.environ["SIGMO_ADMIN_API_KEY"] = "  configured-admin  "
        check(
            "K31 APIConfig reads the dedicated Admin environment variable",
            APIConfig().admin_api_key == "  configured-admin  ",
        )
        del os.environ["SIGMO_ADMIN_API_KEY"]
        check(
            "K32 APIConfig defaults the dedicated Admin variable to empty",
            APIConfig().admin_api_key == "",
        )
    finally:
        if previous_admin_env is None:
            os.environ.pop("SIGMO_ADMIN_API_KEY", None)
        else:
            os.environ["SIGMO_ADMIN_API_KEY"] = previous_admin_env

    auth.reset_keys()
    print(f"\nRESULT: ALL AUTH CONFIG TESTS PASSED ({checks} checks)")


if __name__ == "__main__":
    run()
