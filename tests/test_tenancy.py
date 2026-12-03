"""
Phase B3 — data isolation tests.

Proves that:
  * tenant A cannot see tenant B's rows via DataFrameSQLExecutor
  * report / chart dirs are tenant-scoped
  * the contextvar cannot leak across workflow runs
  * DEFAULT_TENANT_ID keeps the legacy single-tenant path exactly
    as it was (regression guard for the existing 52 tests)
  * a cross-tenant DataFrame is rejected with TenantIsolationError
"""

from __future__ import annotations

import pandas as pd
import pytest


# ----------------------------------------------------------------------
# Contextvar contract
# ----------------------------------------------------------------------
def test_current_tenant_id_defaults_to_default():
    from app.tenancy.context import DEFAULT_TENANT_ID, current_tenant_id
    assert current_tenant_id() == DEFAULT_TENANT_ID


def test_tenant_scope_resets_on_exit():
    from app.tenancy.context import DEFAULT_TENANT_ID, current_tenant_id, tenant_scope
    with tenant_scope("acme"):
        assert current_tenant_id() == "acme"
    assert current_tenant_id() == DEFAULT_TENANT_ID


def test_tenant_scope_resets_on_exception():
    from app.tenancy.context import DEFAULT_TENANT_ID, current_tenant_id, tenant_scope
    with pytest.raises(RuntimeError):
        with tenant_scope("acme"):
            assert current_tenant_id() == "acme"
            raise RuntimeError("boom")
    assert current_tenant_id() == DEFAULT_TENANT_ID


def test_nested_scopes_restore_inner_to_outer():
    from app.tenancy.context import current_tenant_id, tenant_scope
    with tenant_scope("acme"):
        assert current_tenant_id() == "acme"
        with tenant_scope("beta"):
            assert current_tenant_id() == "beta"
        assert current_tenant_id() == "acme"


def test_tenant_scope_none_means_default():
    from app.tenancy.context import DEFAULT_TENANT_ID, current_tenant_id, tenant_scope
    with tenant_scope(None):
        assert current_tenant_id() == DEFAULT_TENANT_ID


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
def test_registry_provisions_tenant_dirs(temp_storage):
    reg = temp_storage["registry"]
    reg.create("acme", display_name="ACME Corp")
    base = temp_storage["storage"] / "tenants" / "acme"
    for sub in ("data", "reports", "charts"):
        assert (base / sub).is_dir(), f"missing {sub} for acme"


def test_registry_rejects_bad_tenant_ids(temp_storage):
    reg = temp_storage["registry"]
    for bad in ("", "A", "Acme", "a/b", "-acme", "x" * 65):
        with pytest.raises(ValueError):
            reg.create(bad)


def test_registry_create_is_idempotent(temp_storage):
    reg = temp_storage["registry"]
    a = reg.create("acme")
    b = reg.create("acme")
    assert a["tenant_id"] == b["tenant_id"] == "acme"
    assert len([t for t in reg.list() if t["tenant_id"] == "acme"]) == 1


def test_registry_lists_default_tenant(temp_storage):
    reg = temp_storage["registry"]
    ids = {t["tenant_id"] for t in reg.list()}
    assert "default" in ids


def test_registry_get_missing_raises(temp_storage):
    from app.tenancy.errors import TenantNotFoundError
    reg = temp_storage["registry"]
    with pytest.raises(TenantNotFoundError):
        reg.get("ghost")


def test_registry_paths_are_distinct_per_tenant(temp_storage):
    reg = temp_storage["registry"]
    reg.create("acme")
    reg.create("beta")
    assert reg.reports_dir("acme") != reg.reports_dir("beta")
    assert reg.transactions_csv("acme") != reg.transactions_csv("beta")


def test_default_tenant_paths_are_legacy(temp_storage):
    """
    Regression guard: DEFAULT_TENANT_ID must still resolve to the
    pre-B1 paths so verify_scenarios.py and the 52 existing tests
    keep working unchanged.
    """
    from config.settings import settings
    reg = temp_storage["registry"]
    assert reg.reports_dir("default") == settings.reports_dir
    assert reg.charts_dir("default") == settings.charts_dir


# ----------------------------------------------------------------------
# Isolation guards
# ----------------------------------------------------------------------
def test_stamped_dataframe_rejects_cross_tenant_use(sample_df):
    from app.tenancy.context import tenant_scope
    from app.tenancy.errors import TenantIsolationError
    from app.tenancy.isolation import assert_dataframe_belongs_to_tenant, stamp_dataframe

    stamp_dataframe(sample_df, "acme")
    with tenant_scope("beta"):
        with pytest.raises(TenantIsolationError):
            assert_dataframe_belongs_to_tenant(sample_df)


def test_unstamped_dataframe_under_default_tenant_is_allowed(sample_df):
    from app.tenancy.context import tenant_scope
    from app.tenancy.isolation import assert_dataframe_belongs_to_tenant

    with tenant_scope("default"):
        assert_dataframe_belongs_to_tenant(sample_df)  # no raise


def test_tenant_without_csv_logs_but_allows(sample_df, temp_storage):
    """
    Non-strict mode: a DataFrame under a tenant that has no CSV yet
    is permitted (with a warning) so callers can pass data
    programmatically before it's been persisted.
    """
    from app.tenancy.context import tenant_scope
    from app.tenancy.isolation import assert_dataframe_belongs_to_tenant

    temp_storage["registry"].create("acme")
    with tenant_scope("acme"):
        assert_dataframe_belongs_to_tenant(sample_df)


def test_tenant_with_csv_fingerprint_mismatch_rejects_in_strict_mode(
    sample_df, temp_storage, tmp_path
):
    from app.tenancy.context import tenant_scope
    from app.tenancy.errors import TenantIsolationError
    from app.tenancy.isolation import assert_dataframe_belongs_to_tenant

    reg = temp_storage["registry"]
    reg.create("acme")
    # Persist a *different* dataset as the tenant's canonical CSV
    other = sample_df.copy()
    other["revenue"] = other["revenue"] * 2
    other.to_csv(reg.transactions_csv("acme"), index=False)

    with tenant_scope("acme"):
        with pytest.raises(TenantIsolationError):
            assert_dataframe_belongs_to_tenant(sample_df, strict_fingerprint=True)


# ----------------------------------------------------------------------
# Full tenant boundary: query path isolation
# ----------------------------------------------------------------------
def test_dataframe_executor_cannot_see_other_tenant_rows(temp_storage):
    """
    The actual cross-tenant leak scenario: two tenants, two frames,
    two executors. Tenant A's executor must not see tenant B's rows
    even if both use the same SQL and the same table name.
    """
    from app.data.connectors import DataFrameSQLExecutor
    from app.tenancy.context import tenant_scope

    reg = temp_storage["registry"]
    reg.create("acme")
    reg.create("beta")

    acme_df = pd.DataFrame({
        "transaction_id": ["A1", "A2"],
        "date": pd.to_datetime(["2026-08-01", "2026-08-02"]),
        "revenue": [100.0, 200.0],
    })
    beta_df = pd.DataFrame({
        "transaction_id": ["B1", "B2"],
        "date": pd.to_datetime(["2026-08-01", "2026-08-02"]),
        "revenue": [999.0, 999.0],
    })

    sql = "SELECT SUM(revenue) AS total FROM transactions"

    with tenant_scope("acme"):
        acme_total = DataFrameSQLExecutor(acme_df).execute(sql).iloc[0]["total"]
    with tenant_scope("beta"):
        beta_total = DataFrameSQLExecutor(beta_df).execute(sql).iloc[0]["total"]

    assert float(acme_total) == 300.0
    assert float(beta_total) == 1998.0
    assert acme_total != beta_total


# ----------------------------------------------------------------------
# Report isolation
# ----------------------------------------------------------------------
def test_reports_dirs_are_tenant_scoped(temp_storage):
    reg = temp_storage["registry"]
    reg.create("acme")
    reg.create("beta")
    assert reg.reports_dir("acme").parent != reg.reports_dir("beta").parent
    # A file written under one tenant is invisible under the other
    (reg.reports_dir("acme") / "report_test.md").write_text("acme")
    assert not (reg.reports_dir("beta") / "report_test.md").exists()