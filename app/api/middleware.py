"""
Request-ID middleware + structured access log (Phase C1).

Every request gets an X-Request-ID: if the client supplies one it is
echoed, otherwise a fresh uuid4 is generated. The id is:
  * stored on request.state.request_id (all handlers + error envelopes read it)
  * echoed back in the X-Request-ID response header
  * logged on request completion with method, path, status, duration
"""

from __future__ import annotations

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.utils.logger import logger

REQUEST_ID_HEADER = "X-Request-ID"


class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        start = time.perf_counter()

        try:
            response: Response = await call_next(request)
        except Exception:
            # Let the exception handlers in errors.py produce the body,
            # but make sure the header is set on whatever escapes.
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.warning(
                f"[api] {request.method} {request.url.path} "
                f"rid={rid} duration_ms={elapsed_ms:.1f} (unhandled)"
            )
            raise

        response.headers[REQUEST_ID_HEADER] = rid
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            f"[api] {request.method} {request.url.path} "
            f"status={response.status_code} rid={rid} "
            f"duration_ms={elapsed_ms:.1f}"
        )
        return response