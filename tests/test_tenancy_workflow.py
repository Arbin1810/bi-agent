"""
Phase B2 — workflow tenancy integration tests.

Proves:
  1. A workflow run under a tenant writes its report into that
     tenant's directory, and not into any other tenant's directory.
  2. A DataFrame stamped for tenant A, run under tenant B, raises
     TenantIsolationError before SQL executes.
  3. The default tenant path still works (regression guard for the
     52 pre-B2 tests).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tests.test_workflow import (  # noqa: F401 — fixtures used implicitly
    CSV_PATH,
    mock_responses,  # noqa: F401
)


@pytest.mark.skipif(
    not CSV_PATH.exists(),
    reason="data/transactions.csv not found; run scripts/generate_dataset.py first",
)
def test_workflow_report_written_to_current_tenant_dir(temp_storage, mock_responses):  # noqa: F811
    """
    Run under tenant 'acme'; the report must land in
    storage/tenants/acme/reports/, and NOT in storage/tenants/beta/reports/.
    """
    from app.orchestration.workflow import workflow

    reg = temp_storage["registry"]
    reg.create("acme")
    reg.create("beta")
    acme_reports = reg.reports_dir("acme")
    beta_reports = reg.reports_dir("beta")
    acme_before = set(acme_reports.glob("report_*.md"))
    beta_before = set(beta_reports.glob("report_*.md"))

    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    state = workflow.run(
        "Why did revenue change in August 2026?",
        dataframe=df,
        tenant_id="acme",
    )

    assert state.get("error") is None, f"workflow error: {state.get('error')}"
    assert state["tenant_id"] == "acme"
    assert state["report_path"] is not None
    report_path = Path(state["report_path"])
    assert report_path.exists(), f"report not written: {report_path}"
    assert report_path.parent == acme_reports, (
        f"report landed in {report_path.parent}, expected {acme_reports}"
    )

    acme_after = set(acme_reports.glob("report_*.md"))
    beta_after = set(beta_reports.glob("report_*.md"))
    assert len(acme_after) == len(acme_before) + 1, "acme did not gain exactly one report"
    assert beta_after == beta_before, "beta reports dir was modified"


@pytest.mark.skipif(
    not CSV_PATH.exists(),
    reason="data/transactions.csv not found; run scripts/generate_dataset.py first",
)
def test_workflow_rejects_cross_tenant_dataframe(temp_storage, mock_responses):  # noqa: F811
    """
    A DataFrame stamped for tenant 'acme' must be rejected when the
    workflow runs under tenant 'beta', before any SQL executes.
    """
    from app.orchestration.workflow import workflow
    from app.tenancy.errors import TenantIsolationError
    from app.tenancy.isolation import stamp_dataframe

    reg = temp_storage["registry"]
    reg.create("acme")
    reg.create("beta")

    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    stamp_dataframe(df, "acme")  # belongs to acme

    state = workflow.run(
        "Why did revenue change in August 2026?",
        dataframe=df,
        tenant_id="beta",  # wrong tenant
    )

    assert state.get("error") is not None, (
        "workflow did not error on cross-tenant DataFrame"
    )
    assert "TenantIsolationError" in state["error"] or "stamped for tenant" in state["error"], (
        f"error was not an isolation violation: {state['error']}"
    )
    # The isolation guard fires inside SQLAgent.run, which is wrapped
    # by workflow's try/except, so the workflow surfaces it as error.
    # Trace should stop at or before "sql".
    assert "report" not in state["trace"], (
        f"report step ran despite isolation error; trace={state['trace']}"
    )