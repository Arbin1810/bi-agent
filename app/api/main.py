"""
FastAPI app factory (Phase C1).

create_app() is the single place the app is assembled: middleware,
exception handlers, routers. Both entrypoints use it:

    uvicorn app.api.main:create_app --factory --reload
    uvicorn main:app --reload                (root main.py re-exports it)

Routers registered here:
    /health              — C1
    /api/v1/...          — existing routes (app.api.routes.router)
    /api/v1/...          — tenant + auth routes (C2+, added later)

No business logic lives in this file. It wires things together.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.errors import register_exception_handlers
from app.api.middleware import RequestIDMiddleware


def create_app() -> FastAPI:
    app = FastAPI(
        title="Autonomous BI Agent",
        version="2.0.0",
        description="Multi-tenant business intelligence pipeline.",
    )

    # Middleware — order matters: CORS outermost so preflight works,
    # RequestID next so every handler sees request.state.request_id.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIDMiddleware)

    # Error envelope for every exception class.
    register_exception_handlers(app)

    # Health check — defined here (tiny, no separate router file).
    @app.get("/health", tags=["health"])
    def health():
        return {"status": "ok", "version": app.version}

    # Existing routes — untouched, same prefix as before.
    # Deferred import: routes.py imports workflow at module level, and
    # we want the app factory importable without loading the whole
    # pipeline (matters for tests).
    from app.api.routes import router as legacy_router
    app.include_router(legacy_router, prefix="/api/v1")

    return app