"""
Tenant-facing routes (Phase C2).

Right now: one endpoint — GET /api/v1/tenants/me — which proves the
auth pipeline works end-to-end. It returns the resolved tenant id and
display name for the current bearer token.

C3+ will add tenant-scoped analysis endpoints here (or in a sibling
module) — for now, this is the minimum that exercises the middleware,
the dependency, and the contextvar all at once.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.auth import get_current_tenant
from app.tenancy import current_tenant_id, registry

router = APIRouter(tags=["tenants"])


@router.get("/tenants/me")
def me(tenant_id: str = Depends(get_current_tenant)) -> dict:
    """
    Return the tenant the current API key resolves to.

    Two assertions in one response:
      * `tenant_id` is the value the auth dependency resolved
      * `context_tenant_id` is the value the middleware's tenant_scope
        set in the contextvar

    If those two ever disagree, the middleware/dependency wiring is
    broken — that's what this route is here to prove.
    """
    row = registry.get(tenant_id)
    return {
        "tenant_id": tenant_id,
        "display_name": row.get("display_name"),
        "context_tenant_id": current_tenant_id(),
        "authenticated": True,
    }