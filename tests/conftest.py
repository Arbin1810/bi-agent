"""
Phase B conftest. Additive only.

  * temp_storage — per-test isolated storage tree + TenantRegistry
  * clean_tenant_scope — autouse, resets the contextvar between tests
"""

from __future__ import annotations

from pathlib import Path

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
    Isolated storage tree + registry for tenancy tests.

    Rebinds the `registry` name in EVERY module that did
    `from app.tenancy.registry import registry` at import time.
    Patching the source module alone is not sufficient because
    `from X import Y` binds Y as a local name in the importer.
    """
    from app.tenancy.registry import TenantRegistry
    from config.settings import settings

    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "storage_path", str(storage), raising=False)

    reg = TenantRegistry(db_path=storage / "tenants.db")

    # Patch every module that imported the registry by name.
    import app.tenancy.registry as registry_mod
    monkeypatch.setattr(registry_mod, "registry", reg, raising=False)

    import app.tenancy.config as config_mod
    if hasattr(config_mod, "registry"):
        monkeypatch.setattr(config_mod, "registry", reg, raising=False)

    import app.tenancy.isolation as isolation_mod
    if hasattr(isolation_mod, "registry"):
        monkeypatch.setattr(isolation_mod, "registry", reg, raising=False)

    import app.llm.usage as usage_mod
    if hasattr(usage_mod, "registry"):
        monkeypatch.setattr(usage_mod, "registry", reg, raising=False)

    # llm.client has no `registry` import — it uses config/usage, which
    # are now rebound above. Nothing else to patch there.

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