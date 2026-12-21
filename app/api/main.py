"""
FastAPI app factory (Phase C1 + C2 + C3 + C4 + C5).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import RequestTenantMiddleware
from app.api.errors import register_exception_handlers
from app.api.middleware import RequestIDMiddleware


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Startup: nothing to do (worker is a module-level singleton).
    Shutdown: wait for in-flight jobs so results are persisted."""
    yield
    from app.api.worker import worker
    worker.shutdown()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Autonomous BI Agent",
        version="2.3.0",
        description="Multi-tenant business intelligence pipeline.",
        lifespan=_lifespan,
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

    from app.api.tenants import router as tenants_router
    app.include_router(tenants_router, prefix="/api/v1")

    from app.api.analysis import router as analysis_router
    app.include_router(analysis_router, prefix="/api/v1")

    from app.api.jobs import router as jobs_router
    app.include_router(jobs_router, prefix="/api/v1")

    from app.api.artifacts import router as artifacts_router
    app.include_router(artifacts_router, prefix="/api/v1")

    from app.api.routes import router as legacy_router
    app.include_router(legacy_router, prefix="/api/v1")

    return app