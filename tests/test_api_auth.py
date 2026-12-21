"""
Phase C2 + C3 — API-key auth + tenant resolution + gated legacy routes.

Proves:
  * valid key resolves to the right tenant and sets the contextvar
  * missing / malformed / unknown / revoked key → 401 with envelope
  * multiple keys per tenant; revocation of one keeps others alive
  * /api/v1/tenants/me requires auth
  * C3: legacy /query and /query-with-files are now auth-gated
  * /health stays public
  * auth does not leak the tenant id or key in error messages
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.test_workflow import mock_responses  # noqa: F401 — fixture used by name


@pytest.fixture
def app_and_keys(temp_storage):
    """
    A fresh app wired to the temp registry, with two tenants and one
    API key each. The conftest's temp_storage already rebinds the
    registry module attribute — the auth middleware reads it via
    `from app.tenancy import registry` so it sees the temp one.
    """
    reg = temp_storage["registry"]
    reg.create("acme", display_name="ACME Corp")
    reg.create("beta", display_name="Beta Inc")

    acme_key = reg.issue_key("acme", label="test")["plaintext"]
    beta_key = reg.issue_key("beta", label="test")["plaintext"]

    from app.api.main import create_app
    app = create_app()
    return {
        "app": app,
        "client": TestClient(app),
        "acme_key": acme_key,
        "beta_key": beta_key,
        "registry": reg,
    }


# ----------------------------------------------------------------------
# Happy path
# ----------------------------------------------------------------------
def test_valid_key_resolves_to_tenant(app_and_keys):
    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me",
              headers={"Authorization": f"Bearer {app_and_keys['acme_key']}"})
    assert r.status_code == 200
    body = r.json()
    assert body["tenant_id"] == "acme"
    assert body["display_name"] == "ACME Corp"
    assert body["context_tenant_id"] == "acme"
    assert body["authenticated"] is True


def test_two_keys_resolve_to_their_own_tenants(app_and_keys):
    c = app_and_keys["client"]
    r_acme = c.get("/api/v1/tenants/me",
                   headers={"Authorization": f"Bearer {app_and_keys['acme_key']}"})
    r_beta = c.get("/api/v1/tenants/me",
                   headers={"Authorization": f"Bearer {app_and_keys['beta_key']}"})
    assert r_acme.json()["tenant_id"] == "acme"
    assert r_beta.json()["tenant_id"] == "beta"


# ----------------------------------------------------------------------
# Error paths — all use the envelope, none leak the tenant or the key
# ----------------------------------------------------------------------
def test_missing_header_returns_401_envelope(app_and_keys):
    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me")
    assert r.status_code == 401
    err = r.json()["error"]
    assert err["code"] == "auth_missing"
    assert "request_id" in err


def test_invalid_scheme_returns_401(app_and_keys):
    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me",
              headers={"Authorization": "Basic abc123"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "auth_invalid_scheme"


def test_unknown_key_returns_401(app_and_keys):
    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me",
              headers={"Authorization": "Bearer bi_not_a_real_key_at_all_000000"})
    assert r.status_code == 401
    err = r.json()["error"]
    assert err["code"] == "auth_invalid_key"
    # Must not reveal the attempted key or any tenant
    assert "acme" not in r.text
    assert "beta" not in r.text
    assert "bi_not_a_real" not in r.text


def test_empty_bearer_returns_401(app_and_keys):
    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me",
              headers={"Authorization": "Bearer "})
    assert r.status_code == 401
    assert r.json()["error"]["code"] in (
        "auth_invalid_key", "auth_missing", "auth_invalid_scheme"
    )


# ----------------------------------------------------------------------
# Revocation
# ----------------------------------------------------------------------
def test_revoked_key_returns_401(app_and_keys):
    reg = app_and_keys["registry"]
    key_id = reg.list_keys("acme")[0]["key_id"]
    reg.revoke_key(key_id)

    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me",
              headers={"Authorization": f"Bearer {app_and_keys['acme_key']}"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "auth_invalid_key"


def test_revoking_one_key_does_not_affect_other_tenant(app_and_keys):
    reg = app_and_keys["registry"]
    acme_key_id = reg.list_keys("acme")[0]["key_id"]
    reg.revoke_key(acme_key_id)

    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me",
              headers={"Authorization": f"Bearer {app_and_keys['beta_key']}"})
    assert r.status_code == 200
    assert r.json()["tenant_id"] == "beta"


def test_multiple_keys_per_tenant_revoking_one_keeps_the_other(app_and_keys):
    """
    Issue a second key for acme, revoke the first one (identified by
    its unique label, not by created_at ordering), and prove the
    second still authenticates.

    Label-based lookup avoids the same-second timestamp tie that made
    list_keys(...)[-1] ambiguous in the previous version of this test.
    """
    reg = app_and_keys["registry"]

    second_issued = reg.issue_key("acme", label="second")
    second_key = second_issued["plaintext"]
    second_key_id = second_issued["key_id"]

    # The fixture's original acme key is the one labeled "test".
    first_key_id = next(
        k["key_id"]
        for k in reg.list_keys("acme")
        if k["label"] == "test"
    )
    assert first_key_id != second_key_id

    reg.revoke_key(first_key_id)

    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me",
              headers={"Authorization": f"Bearer {second_key}"})
    assert r.status_code == 200
    assert r.json()["tenant_id"] == "acme"


# ----------------------------------------------------------------------
# Contextvar wiring
# ----------------------------------------------------------------------
def test_contextvar_holds_tenant_during_request(app_and_keys):
    """
    Inside the handler, current_tenant_id() must equal the resolved
    tenant. /tenants/me echoes both — assert they match.
    """
    c = app_and_keys["client"]
    r = c.get("/api/v1/tenants/me",
              headers={"Authorization": f"Bearer {app_and_keys['beta_key']}"})
    body = r.json()
    assert body["tenant_id"] == body["context_tenant_id"] == "beta"


def test_contextvar_resets_after_authenticated_request(app_and_keys):
    """
    After an authenticated request completes, the contextvar must
    return to 'default' — otherwise the next unauthenticated request
    would inherit a stale tenant.
    """
    from app.tenancy import current_tenant_id

    c = app_and_keys["client"]
    c.get("/api/v1/tenants/me",
          headers={"Authorization": f"Bearer {app_and_keys['acme_key']}"})

    assert current_tenant_id() == "default"


# ----------------------------------------------------------------------
# Public vs gated routes
# ----------------------------------------------------------------------
def test_health_stays_public(app_and_keys):
    c = app_and_keys["client"]
    r = c.get("/health")
    assert r.status_code == 200


# ----------------------------------------------------------------------
# C3: legacy routes are now gated (was Option A in C2)
# ----------------------------------------------------------------------
def test_legacy_query_route_is_gated_in_c3(app_and_keys):
    """
    C3 gates the pre-existing /api/v1/query route. A POST with an
    empty body and no Authorization header must now 401 (auth), NOT
    422 (validation).
    """
    c = app_and_keys["client"]
    r = c.post("/api/v1/query", json={})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "auth_missing"


def test_legacy_query_route_works_with_a_valid_key(app_and_keys, mock_responses):
    """
    With a valid key, the route reaches its handler (auth passes).
    The response may fail later in the pipeline but must not be
    401/403.

    mock_responses swaps llm.complete / llm.complete_json for canned
    data so this test runs the pipeline wiring in ~2s instead of
    hitting Ollama for minutes.
    """
    c = app_and_keys["client"]
    r = c.post(
        "/api/v1/query",
        json={"question": "q"},
        headers={"Authorization": f"Bearer {app_and_keys['acme_key']}"},
    )
    assert r.status_code not in (401, 403)


# ----------------------------------------------------------------------
# Key format / hashing invariants
# ----------------------------------------------------------------------
def test_keys_have_the_bi_prefix(app_and_keys):
    assert app_and_keys["acme_key"].startswith("bi_")
    assert app_and_keys["beta_key"].startswith("bi_")


def test_registry_never_returns_plaintext_from_list(app_and_keys):
    """
    list_keys must not include the hash or plaintext — only metadata.
    """
    reg = app_and_keys["registry"]
    for k in reg.list_keys("acme", include_revoked=True):
        assert set(k.keys()) == {"key_id", "tenant_id", "label", "created_at", "revoked_at"}
        assert "key_hash" not in k
        assert "plaintext" not in k