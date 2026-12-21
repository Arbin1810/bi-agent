"""
Uniform error envelope + exception handlers (Phase C1).

Every error response — validation, HTTP, or application — returns the
same JSON shape:

    {"error": {"code": "<machine_code>",
               "message": "<human message>",
               "request_id": "<id>",
               "detail": <optional extra>}}

Handlers are registered in app/api/main.py::create_app().
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.tenancy.errors import (
    TenantBudgetExceeded,
    TenantIsolationError,
    TenantNotFoundError,
    TenantError,
)
from app.utils.logger import logger


def _envelope(code: str, message: str, request_id: str, detail=None) -> dict:
    body = {"error": {"code": code, "message": message, "request_id": request_id}}
    if detail is not None:
        body["error"]["detail"] = detail
    return body


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def register_exception_handlers(app: FastAPI) -> None:
    """Attach every handler to the app. Called from create_app()."""

    @app.exception_handler(TenantNotFoundError)
    async def _tenant_not_found(request: Request, exc: TenantNotFoundError):
        return JSONResponse(
            status_code=404,
            content=_envelope("tenant_not_found", str(exc), _request_id(request)),
        )

    @app.exception_handler(TenantIsolationError)
    async def _tenant_isolation(request: Request, exc: TenantIsolationError):
        return JSONResponse(
            status_code=403,
            content=_envelope("tenant_isolation", str(exc), _request_id(request)),
        )

    @app.exception_handler(TenantBudgetExceeded)
    async def _tenant_budget(request: Request, exc: TenantBudgetExceeded):
        return JSONResponse(
            status_code=402,
            content=_envelope("tenant_budget_exceeded", str(exc), _request_id(request)),
        )

    @app.exception_handler(TenantError)
    async def _tenant_generic(request: Request, exc: TenantError):
        return JSONResponse(
            status_code=400,
            content=_envelope("tenant_error", str(exc), _request_id(request)),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content=_envelope(
                "validation_error",
                "Request validation failed",
                _request_id(request),
                detail=exc.errors(),
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content=_envelope(
                "http_error",
                str(exc.detail),
                _request_id(request),
            ),
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        logger.exception("Unhandled API error")
        return JSONResponse(
            status_code=500,
            content=_envelope(
                "internal_error",
                "An internal error occurred",
                _request_id(request),
            ),
        )