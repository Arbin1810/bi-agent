"""
Multi-tenancy foundation (Phase B1).

Public API:
    from app.tenancy import (
        DEFAULT_TENANT_ID,
        TenantContext,
        current_tenant_id,
        tenant_scope,
        TenantIsolationError,
        TenantRegistry,
        registry,
    )
"""

from app.tenancy.context import (
    DEFAULT_TENANT_ID,
    TenantContext,
    current_tenant_id,
    tenant_scope,
)
from app.tenancy.errors import TenantIsolationError, TenantNotFoundError
from app.tenancy.registry import TenantRegistry, registry

__all__ = [
    "DEFAULT_TENANT_ID",
    "TenantContext",
    "current_tenant_id",
    "tenant_scope",
    "TenantIsolationError",
    "TenantNotFoundError",
    "TenantRegistry",
    "registry",
]