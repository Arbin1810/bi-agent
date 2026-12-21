"""
Phase B conftest. Additive only.

  * temp_storage — per-test isolated storage tree + TenantRegistry,
    with `registry` rebound in every module that imported it by name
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
    Isolated storage tree + registry for tenancy/API tests.

    Rebinds `registry` in EVERY module that did
    `from app.tenancy... import registry` (or `from app.tenancy import
    registry`) at import time. Patching the source module alone is not
    sufficient — `from X import Y` binds Y as a local name in the
    importer, so each consumer must be rebound explicitly.

    If you add a new module that imports `registry` by name, add it
    to the rebind list below.
    """
    from app.tenancy.registry import TenantRegistry
    from config.settings import settings

    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "storage_path", str(storage), raising=False)

    reg = TenantRegistry(db_path=storage / "tenants.db")

    # Rebinding helper: patch `registry` in a module only if it's there.
    def _rebind(mod_name: str) -> None:
        try:
            mod = __import__(mod_name, fromlist=["registry"])
        except ImportError:
            return
        if hasattr(mod, "registry"):
            monkeypatch.setattr(mod, "registry", reg, raising=False)

    # Modules that import the registry by name. Keep this list current.
    for mod_name in (
        "app.tenancy.registry",
        "app.tenancy.config",
        "app.tenancy.isolation",
        "app.llm.usage",
        "app.api.auth",       # C2: RequestTenantMiddleware reads registry
        "app.api.tenants",    # C2: /tenants/me route reads registry
    ):
        _rebind(mod_name)

    yield {"storage": storage, "registry": reg}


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