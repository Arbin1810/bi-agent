"""
FastAPI app factory (Phase C1 + C2).

create_app() assembles: middleware (CORS, RequestID, RequestTenant),
exception handlers, routers.

    uvicorn app.api.main:create_app --factory --reload
    uvicorn main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import RequestTenantMiddleware
from app.api.errors import register_exception_handlers
from app.api.middleware import RequestIDMiddleware


def create_app() -> FastAPI:
    app = FastAPI(
        title="Autonomous BI Agent",
        version="2.0.0",
        description="Multi-tenant business intelligence pipeline.",
    )

    # Middleware order: CORS outer, RequestID, then RequestTenant
    # innermost (so request.state.request_id exists when RequestTenant
    # runs, and CORS headers are added on every response).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(RequestTenantMiddleware)

    register_exception_handlers(app)

    @app.get("/health", tags=["health"])
    def health():
        return {"status": "ok", "version": app.version}

    # Tenant-aware routes (C2). Auth via Depends(get_current_tenant).
    from app.api.tenants import router as tenants_router
    app.include_router(tenants_router, prefix="/api/v1")

    # Legacy routes — public until C3 gates them.
    from app.api.routes import router as legacy_router
    app.include_router(legacy_router, prefix="/api/v1")

    return app