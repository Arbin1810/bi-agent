"""
Phase B conftest. Additive only — no existing test in tests/ needs
changing. Provides:
  * temp_storage — a per-test isolated storage tree + tenant registry,
    so tenancy tests never touch the real storage/tenants.db
  * clean_tenant_scope — autouse, resets the contextvar between tests
    so a failing test can't leak a scope into the next one
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def clean_tenant_scope():
    """
    Autouse: force every test to start and end with no tenant scope
    active. This makes the contextvar leak-proof regardless of test
    order. No-op if the tenancy package hasn't been imported yet.
    """
    try:
        from app.tenancy.context import DEFAULT_TENANT_ID, current_tenant_id, tenant_scope
    except ImportError:
        yield
        return

    assert current_tenant_id() == DEFAULT_TENANT_ID, (
        "contextvar polluted before test started"
    )
    with tenant_scope(DEFAULT_TENANT_ID):
        yield
    assert current_tenant_id() == DEFAULT_TENANT_ID, (
        "test did not reset the tenant contextvar"
    )


@pytest.fixture
def temp_storage(tmp_path, monkeypatch):
    """
    Isolated storage tree + registry for tenancy tests. Monkeypatches
    settings.storage_path so tenant dirs land under tmp_path.

    Yields a small handle: {storage: Path, registry: TenantRegistry}.
    """
    try:
        from app.tenancy.registry import TenantRegistry
    except ImportError:
        pytest.skip("app.tenancy not installed")

    from config.settings import settings

    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "storage_path", str(storage), raising=False)

    # Fresh registry backed by the temp DB
    registry = TenantRegistry(db_path=storage / "tenants.db")

    # Replace the module-level singleton so code under test sees it
    import app.tenancy.registry as registry_mod
    monkeypatch.setattr(registry_mod, "registry", registry, raising=False)

    yield {"storage": storage, "registry": registry}


@pytest.fixture
def sample_df():
    """A tiny transactions-shaped frame; deterministic, no LLM needed."""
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