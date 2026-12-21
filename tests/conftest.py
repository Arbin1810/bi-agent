"""
Phase B conftest, extended in C4.

  * temp_storage — per-test isolated storage tree + TenantRegistry
    + JobStore, with singletons rebound in every module that imported
    them by name
  * clean_tenant_scope — autouse, resets the contextvar between tests
"""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def clean_tenant_scope():
    try:
        from app.tenancy.context import DEFAULT_TENANT_ID, current_tenant_id, tenant_scope
    except ImportError:
        yield
        return

    assert current_tenant_id() == DEFAULT_TENANT_ID
    with tenant_scope(DEFAULT_TENANT_ID):
        yield
    assert current_tenant_id() == DEFAULT_TENANT_ID


@pytest.fixture
def temp_storage(tmp_path, monkeypatch):
    """
    Isolated storage tree + registry + job_store for tenancy/API tests.

    Rebinds `registry`, `job_store`, and `worker` in EVERY module that
    imported them by name. `from X import Y` binds Y as a local name
    in the importer, so each consumer must be rebound explicitly.
    """
    from app.tenancy.registry import TenantRegistry
    from config.settings import settings

    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "storage_path", str(storage), raising=False)

    reg = TenantRegistry(db_path=storage / "tenants.db")

    # Fresh JobStore backed by the temp dir
    from app.api.job_store import JobStore
    jstore = JobStore(db_path=storage / "jobs.db")

    def _rebind(mod_name: str, attr: str, value) -> None:
        try:
            mod = __import__(mod_name, fromlist=[attr])
        except ImportError:
            return
        if hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, value, raising=False)

    # registry consumers
    for mod_name in (
        "app.tenancy.registry",
        "app.tenancy.config",
        "app.tenancy.isolation",
        "app.llm.usage",
        "app.api.auth",
        "app.api.tenants",
        "app.api.analysis",
        "app.api.jobs",
    ):
        _rebind(mod_name, "registry", reg)

    # job_store consumers (C4)
    for mod_name in (
        "app.api.job_store",
        "app.api.jobs",
        "app.api.worker",
    ):
        _rebind(mod_name, "job_store", jstore)

    # worker: swap the singleton for a fresh instance so a previous
    # test's shutdown flag or leftover pool doesn't leak in.
    try:
        import app.api.worker as worker_mod
        if hasattr(worker_mod, "worker"):
            new_worker = worker_mod.JobWorker()
            monkeypatch.setattr(worker_mod, "worker", new_worker, raising=False)
    except ImportError:
        pass

    yield {"storage": storage, "registry": reg, "job_store": jstore}


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4"],
        "date": pd.to_datetime(["2026-07-15", "2026-07-20", "2026-08-10", "2026-08-15"]),
        "region": ["Region_A", "Region_B", "Region_A", "Region_B"],
        "product_id": ["P001", "P002", "P007", "P001"],
        "branch": ["Branch_A1", "Branch_B1", "Branch_A1", "Branch_B1"],
        "customer_segment": ["Premium", "Loyal", "Regular", "Occasional"],
        "quantity": [2, 1, 3, 2],
        "unit_price": [100.0, 50.0, 80.0, 75.0],
        "discount": [0.0, 0.0, 0.0, 0.0],
        "revenue": [200.0, 50.0, 240.0, 150.0],
        "cost": [160.0, 40.0, 220.8, 120.0],
        "profit": [40.0, 10.0, 19.2, 30.0],
        "order_status": ["Completed", "Completed", "Cancelled", "Completed"],
    })