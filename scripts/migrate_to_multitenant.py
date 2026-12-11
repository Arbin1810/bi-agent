"""
One-shot migration: move a pre-B1 single-tenant deployment into the
multi-tenant layout without breaking anything (Phase B5).

What it does
------------
The B1 design uses DEFAULT_TENANT_ID ("default") as a VIRTUAL tenant
that resolves to the legacy paths — data/transactions.csv,
storage/reports/, storage/charts/. So there is nothing to physically
move. This script's job is to *verify* that invariant and report
what it finds, so an operator can confirm the upgrade is clean.

Steps
-----
1. Ensure "default" is registered in tenants.db (created on first
   registry access, but we assert it explicitly).
2. Report the legacy paths the default tenant resolves to.
3. If data/transactions.csv exists, compute its sha256 and record it
   in storage/tenants.db as the default tenant's "legacy_hash" in its
   config. This is a provenance anchor: if the file later changes
   without a registry update, an operator sees the drift.
4. If storage/reports/ has existing report_*.md files, report their
   count (no move — they remain the default tenant's reports).
5. Exit 0 if everything looks consistent; exit 1 if the default
   tenant's legacy paths are unexpectedly pointing at tenant dirs
   (signals a misconfiguration).

Idempotent: safe to run multiple times.

Usage:
    python scripts/migrate_to_multitenant.py
    python scripts/migrate_to_multitenant.py --dry-run
"""

import argparse
import hashlib
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.tenancy import DEFAULT_TENANT_ID, registry  # noqa: E402
from app.tenancy.config import set_tenant_config  # noqa: E402
from config.settings import settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify pre-B1 deployment is consistent with the "
                    "multi-tenant layout, and stamp the legacy CSV hash.",
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change without writing")
    args = parser.parse_args()

    problems: list[str] = []

    # ---- 1. Default tenant registered? --------------------------------
    existing = registry.get(DEFAULT_TENANT_ID, raise_if_missing=False)
    if existing is None:
        if args.dry_run:
            print("[migrate] would register DEFAULT_TENANT_ID")
        else:
            registry.create(DEFAULT_TENANT_ID,
                            display_name="Default tenant",
                            provision_dirs=False)
            print("[migrate] registered DEFAULT_TENANT_ID")
    else:
        print(f"[migrate] DEFAULT_TENANT_ID already registered "
              f"(created {existing.get('created_at')})")

    # ---- 2. Legacy paths resolution ----------------------------------
    legacy_reports = registry.reports_dir(DEFAULT_TENANT_ID)
    legacy_charts = registry.charts_dir(DEFAULT_TENANT_ID)
    expected_reports = settings.reports_dir
    expected_charts = settings.charts_dir

    print(f"[migrate] default reports -> {legacy_reports}")
    print(f"[migrate] default charts  -> {legacy_charts}")

    if legacy_reports != expected_reports:
        problems.append(
            f"default tenant reports dir ({legacy_reports}) != "
            f"settings.reports_dir ({expected_reports})"
        )
    if legacy_charts != expected_charts:
        problems.append(
            f"default tenant charts dir ({legacy_charts}) != "
            f"settings.charts_dir ({expected_charts})"
        )

    # ---- 3. Legacy CSV hash stamp ------------------------------------
    legacy_csv = _PROJECT_ROOT / "data" / "transactions.csv"
    if legacy_csv.exists():
        csv_hash = hashlib.sha256(legacy_csv.read_bytes()).hexdigest()
        size_mb = legacy_csv.stat().st_size / 1e6
        print(f"[migrate] legacy CSV: {legacy_csv} ({size_mb:.2f} MB)")
        print(f"[migrate] legacy CSV sha256: {csv_hash}")

        current_cfg = (registry.get(DEFAULT_TENANT_ID).get("config") or {})
        if current_cfg.get("legacy_hash") == csv_hash:
            print("[migrate] legacy_hash already recorded (no change)")
        elif args.dry_run:
            print("[migrate] would record legacy_hash in default tenant config")
        else:
            set_tenant_config(DEFAULT_TENANT_ID,
                              **{**current_cfg, "legacy_hash": csv_hash})
            print("[migrate] recorded legacy_hash in default tenant config")
    else:
        print(f"[migrate] no legacy CSV at {legacy_csv} (nothing to stamp)")

    # ---- 4. Legacy reports count -------------------------------------
    if legacy_reports.exists():
        n_reports = len(list(legacy_reports.glob("report_*.md")))
        print(f"[migrate] legacy reports in {legacy_reports}: {n_reports}")
    else:
        print("[migrate] no legacy reports dir yet")

    # ---- 5. Tenant dirs should NOT exist for the default tenant ------
    default_tenant_data_dir = Path(settings.tenants_dir) / DEFAULT_TENANT_ID
    if default_tenant_data_dir.exists():
        print(f"[migrate] note: {default_tenant_data_dir} exists "
              f"(unused by default tenant; harmless if empty)")

    # ---- Result ------------------------------------------------------
    print()
    if problems:
        print(f"[FAIL] {len(problems)} consistency problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1

    if args.dry_run:
        print("[migrate] DRY RUN — no changes written")
    else:
        print("[migrate] migration verified; default tenant is consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())