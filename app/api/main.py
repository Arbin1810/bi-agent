"""
FastAPI app factory (Phase C1 + C2 + C3).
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
        version="2.1.0",
        description="Multi-tenant business intelligence pipeline.",
    )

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

    # C2: tenant routes (auth-gated).
    from app.api.tenants import router as tenants_router
    app.include_router(tenants_router, prefix="/api/v1")

    # C3: analysis routes (auth-gated, canonical path).
    from app.api.analysis import router as analysis_router
    app.include_router(analysis_router, prefix="/api/v1")

    # Legacy routes — now auth-gated in C3.
    from app.api.routes import router as legacy_router
    app.include_router(legacy_router, prefix="/api/v1")

    return app