"""
API-key auth + tenant resolution (Phase C2).

Two pieces:

1. resolve_bearer_token(request) — reads Authorization: Bearer <key>,
   resolves it to a tenant via the registry. Returns the tenant_id or
   raises a typed AuthError with an envelope code.

2. get_current_tenant — FastAPI dependency. Wraps a route so the
   route only runs for an authenticated request; the resolved tenant
   id is injected into the handler. The tenant scope itself is set by
   RequestTenantMiddleware below.

Design notes:
  * Imports `registry` from app.tenancy (module attribute), NOT
    `from app.tenancy.registry import registry` — so the conftest
    rebind works in tests. This is the same isolation pattern that
    fixed the B4 test failures.
  * The middleware enters tenant_scope() for the *request lifetime*
    only on authenticated routes. Public routes (/health, existing
    /api/v1/query until C3) run under DEFAULT_TENANT_ID as before.
  * Auth is opt-in per route via Depends(get_current_tenant). This
    keeps C2 purely additive: the two existing routes stay public
    until C3 gates them.
"""

from __future__ import annotations

from fastapi import Depends, Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.tenancy import registry, tenant_scope
from app.utils.logger import logger


class AuthError(Exception):
    """Typed auth failure with the envelope code the handler should emit."""
    def __init__(self, code: str, message: str, status: int = 401):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _parse_bearer(request: Request) -> str | None:
    auth = request.headers.get("authorization") or ""
    if not auth:
        raise AuthError("auth_missing", "Authorization header is required")
    parts = auth.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise AuthError(
            "auth_invalid_scheme",
            "Authorization must use the Bearer scheme",
        )
    return parts[1].strip()


def resolve_tenant_from_request(request: Request) -> str:
    """
    Read the bearer token, resolve it to a tenant_id via the registry.
    Raises AuthError on any failure. Never leaks which key was tried.
    """
    token = _parse_bearer(request)
    if not token:
        raise AuthError("auth_missing", "Authorization header is required")

    tenant_id = registry.resolve_key(token)
    if tenant_id is None:
        raise AuthError("auth_invalid_key", "API key is invalid or revoked")

    return tenant_id


def get_current_tenant(request: Request) -> str:
    """
    FastAPI dependency. Resolves the tenant from the request's
    Authorization header and enters tenant_scope() for the duration of
    the handler. The route receives the tenant_id as an argument.

    Usage:
        @router.get("/tenants/me")
        def me(tenant_id: str = Depends(get_current_tenant)):
            ...
    """
    tenant_id = resolve_tenant_from_request(request)
    # NOTE: this dependency does NOT itself hold the scope open. The
    # middleware below enters the scope for the whole request when it
    # sees a valid Authorization header. Here we just resolve and
    # return the id.
    return tenant_id


class RequestTenantMiddleware(BaseHTTPMiddleware):
    """
    If the request carries a valid Bearer key, enter tenant_scope()
    for the request lifetime. This is what makes current_tenant_id()
    return the right tenant inside workflow.run / ReportAgent /
    SQLAgent / llm.complete without threading the id through every
    signature.

    Requests without a valid key are passed through unchanged — the
    middleware does NOT reject them. Rejection is per-route, via
    Depends(get_current_tenant). That's why the existing public routes
    keep working in C2 while /api/v1/tenants/me requires auth.

    Contextvar cleanup: try/finally guarantees the scope resets even
    on unhandled exceptions, matching the B1 tenant_scope contract.
    """

    async def dispatch(self, request: Request, call_next):
        auth = request.headers.get("authorization") or ""
        if not auth:
            return await call_next(request)

        # Try to resolve; if it fails, don't enter a scope and let the
        # route (or Depends) produce the 401 with the proper envelope.
        try:
            tenant_id = resolve_tenant_from_request(request)
        except AuthError:
            return await call_next(request)

        with tenant_scope(tenant_id):
            request.state.tenant_id = tenant_id
            return await call_next(request)