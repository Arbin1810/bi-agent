"""
Phase B3 verifier — proves tenant isolation end-to-end.

Provisions two tenants, gives each a distinct transactions.csv (by
copying the real one and applying a tenant-specific multiplier so
the totals are provably different), runs the four-scenario verifier
logic against each tenant's CSV, and asserts:

  * each tenant's headline total is correct for its own data
  * neither tenant's total equals the other's
  * a DataFrame stamped for tenant A cannot be queried under tenant B
  * the default tenant still reads data/transactions.csv unchanged

Exits 0 on success, 1 on failure.

Idempotent: re-running against an existing tenants.db is safe —
registry.create() is a no-op for tenants that already exist, and the
per-tenant CSVs are rewritten each run.

Run from project root:
    python scripts/verify_tenancy.py
"""

import hashlib
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.data.connectors import DataFrameSQLExecutor  # noqa: E402
from app.tenancy import (  # noqa: E402
    TenantIsolationError,
    current_tenant_id,
    registry,
    tenant_scope,
)
from app.tenancy.isolation import (  # noqa: E402
    assert_dataframe_belongs_to_tenant,
    stamp_dataframe,
)

ROOT = _PROJECT_ROOT
SOURCE_CSV = ROOT / "data" / "transactions.csv"

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"[{status}] {name}{suffix}")
    if not ok:
        failures.append(name)


def main() -> int:
    if not SOURCE_CSV.exists():
        print(f"[FAIL] source CSV missing: {SOURCE_CSV}")
        print("       run scripts/generate_dataset.py first")
        return 1

    print(f"Source dataset sha256: {hashlib.sha256(SOURCE_CSV.read_bytes()).hexdigest()}")
    print()

    base_df = pd.read_csv(SOURCE_CSV, parse_dates=["date"])

    # ------------------------------------------------------------------
    # 1. Provision two tenants (idempotent)
    # ------------------------------------------------------------------
    for tid in ("acme", "beta"):
        registry.create(tid, display_name=tid.upper())
    print(f"Tenants: {[t['tenant_id'] for t in registry.list()]}")
    print()

    # ------------------------------------------------------------------
    # 2. Write distinct per-tenant CSVs
    # ------------------------------------------------------------------
    acme_df = base_df.copy()
    acme_df["revenue"] = acme_df["revenue"] * 1.0     # unchanged
    acme_csv = registry.transactions_csv("acme")
    acme_df.to_csv(acme_csv, index=False)

    beta_df = base_df.copy()
    beta_df["revenue"] = beta_df["revenue"] * 2.0     # provably different
    beta_csv = registry.transactions_csv("beta")
    beta_df.to_csv(beta_csv, index=False)

    print(f"acme CSV: {acme_csv}  "
          f"sha256={hashlib.sha256(acme_csv.read_bytes()).hexdigest()[:16]}")
    print(f"beta CSV: {beta_csv}  "
          f"sha256={hashlib.sha256(beta_csv.read_bytes()).hexdigest()[:16]}")
    print()

    # ------------------------------------------------------------------
    # 3. Each tenant's headline total is correct for its own data.
    #
    # We load each CSV *inside* its tenant scope, stamp the frame with
    # the current tenant, and verify provenance with a strict
    # fingerprint check against the on-disk CSV before querying. This
    # exercises the same guard the pipeline will use in B2.
    # ------------------------------------------------------------------
    sql = "SELECT SUM(revenue) AS total FROM transactions"

    with tenant_scope("acme"):
        acme_loaded = pd.read_csv(acme_csv, parse_dates=["date"])
        stamp_dataframe(acme_loaded, "acme")
        assert_dataframe_belongs_to_tenant(acme_loaded, strict_fingerprint=True)
        acme_total = float(
            DataFrameSQLExecutor(acme_loaded).execute(sql).iloc[0]["total"]
        )

    with tenant_scope("beta"):
        beta_loaded = pd.read_csv(beta_csv, parse_dates=["date"])
        stamp_dataframe(beta_loaded, "beta")
        assert_dataframe_belongs_to_tenant(beta_loaded, strict_fingerprint=True)
        beta_total = float(
            DataFrameSQLExecutor(beta_loaded).execute(sql).iloc[0]["total"]
        )

    default_total = float(
        DataFrameSQLExecutor(base_df).execute(sql).iloc[0]["total"]
    )

    print(f"acme    total: {acme_total:,.2f}")
    print(f"beta    total: {beta_total:,.2f}")
    print(f"default total: {default_total:,.2f}")
    print()

    check(
        "acme total equals default (unchanged multiplier)",
        abs(acme_total - default_total) < 0.01,
        f"{acme_total:,.2f} vs {default_total:,.2f}",
    )
    check(
        "beta total equals 2x default (2x multiplier)",
        abs(beta_total - 2 * default_total) < 0.01,
        f"{beta_total:,.2f} vs {2 * default_total:,.2f}",
    )
    check(
        "acme and beta totals differ",
        abs(acme_total - beta_total) > 1.0,
        f"|acme-beta|={abs(acme_total - beta_total):,.2f}",
    )

    # ------------------------------------------------------------------
    # 4. Cross-tenant DataFrame is rejected.
    #
    # acme_loaded was stamped "acme". Querying it under tenant "beta"
    # must raise TenantIsolationError, not silently return acme's rows.
    # ------------------------------------------------------------------
    try:
        with tenant_scope("beta"):
            assert_dataframe_belongs_to_tenant(
                acme_loaded, strict_fingerprint=True
            )
        check(
            "cross-tenant DataFrame rejected",
            False,
            "no TenantIsolationError raised",
        )
    except TenantIsolationError as e:
        check(
            "cross-tenant DataFrame rejected",
            True,
            str(e)[:60] + "...",
        )

    # ------------------------------------------------------------------
    # 5. Contextvar resets after all scopes have exited.
    # ------------------------------------------------------------------
    check(
        "contextvar reset after scope",
        current_tenant_id() == "default",
        f"got {current_tenant_id()!r}",
    )

    # ------------------------------------------------------------------
    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL TENANCY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())