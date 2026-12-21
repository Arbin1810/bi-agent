"""
Phase C1 — API skeleton tests.

Proves:
  * /health returns 200 + the expected shape
  * X-Request-ID is echoed when provided, generated when not
  * the error envelope is uniform for 404s (routed by the handler)
  * the app factory is importable without a live LLM (no pipeline
    import at module load)

No LLM calls. Fast.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

import pytest


@pytest.fixture
def client():
    from app.api.main import create_app
    return TestClient(create_app())


# ----------------------------------------------------------------------
# Health
# ----------------------------------------------------------------------
def test_health_returns_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_health_has_request_id_header(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert "X-Request-ID" in r.headers
    assert r.headers["X-Request-ID"]  # non-empty


# ----------------------------------------------------------------------
# Request-ID propagation
# ----------------------------------------------------------------------
def test_request_id_echoed_when_client_supplies_it(client):
    r = client.get("/health", headers={"X-Request-ID": "test-rid-123"})
    assert r.status_code == 200
    assert r.headers["X-Request-ID"] == "test-rid-123"


def test_request_id_generated_when_absent(client):
    r = client.get("/health")
    rid = r.headers["X-Request-ID"]
    assert rid
    assert len(rid) >= 8  # uuid4 hex[:16]


def test_different_requests_get_different_ids(client):
    rid1 = client.get("/health").headers["X-Request-ID"]
    rid2 = client.get("/health").headers["X-Request-ID"]
    assert rid1 != rid2


# ----------------------------------------------------------------------
# Error envelope on an unknown route (StarletteHTTPException → 404)
# ----------------------------------------------------------------------
def test_unknown_route_uses_error_envelope(client):
    r = client.get("/does-not-exist")
    assert r.status_code == 404
    body = r.json()
    assert "error" in body
    assert body["error"]["code"] == "http_error"
    assert "request_id" in body["error"]
    assert body["error"]["request_id"] == r.headers.get("X-Request-ID")


def test_error_envelope_request_id_matches_header(client):
    r = client.get("/does-not-exist", headers={"X-Request-ID": "abc-999"})
    body = r.json()
    assert body["error"]["request_id"] == "abc-999"
    assert r.headers["X-Request-ID"] == "abc-999"


# ----------------------------------------------------------------------
# App factory is side-effect free at import time
# ----------------------------------------------------------------------
def test_app_factory_importable_without_pipeline():
    """
    create_app() must be importable without instantiating the
    pipeline (no LLM client construction, no DB connect). The routes
    module is imported lazily inside create_app().
    """
    import importlib
    import sys

    # Remove any cached module to force a fresh import check
    for mod in ("app.api.main", "app.api.routes"):
        sys.modules.pop(mod, None)

    main_mod = importlib.import_module("app.api.main")
    app = main_mod.create_app()
    assert app.title == "Autonomous BI Agent"


# ----------------------------------------------------------------------
# Validation envelope
# ----------------------------------------------------------------------
def test_validation_error_uses_envelope(temp_storage):
    """
    C3 gated /api/v1/query behind auth. To reach the 422 validation
    path (empty body), send a VALID key so auth passes, then an empty
    JSON body so FastAPI's schema validation fails and our handler
    wraps the error in the envelope.
    """
    reg = temp_storage["registry"]
    reg.create("default", display_name="Default tenant", provision_dirs=False)
    key = reg.issue_key("default", label="validation-test")["plaintext"]

    from app.api.main import create_app
    c = TestClient(create_app())

    r = c.post(
        "/api/v1/query",
        json={},
        headers={"Authorization": f"Bearer {key}"},
    )
    assert r.status_code == 422, r.text
    body = r.json()
    assert "error" in body
    assert body["error"]["code"] == "validation_error"
    assert "detail" in body["error"]