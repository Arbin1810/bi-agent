"""
Phase C3 — /api/v1/analyze + gated legacy routes tests.

Proves:
  * /analyze requires auth (401 without a key)
  * /analyze runs the pipeline under the authenticated tenant and
    the report lands in the tenant's reports dir
  * CSV upload writes to the TENANT's data dir (not shared uploads/)
  * upload size cap enforced (>100 MB → 413 upload_too_large)
  * non-CSV upload → 415 upload_not_csv
  * cross-tenant: tenant A's upload cannot be read by tenant B
  * legacy /query and /query-with-files now require auth (401)
  * the legacy routes still work with a valid key

The workflow itself is mocked at the same seam test_workflow.py uses
(llm.complete / llm.complete_json) so tests are fast and LLM-free.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.test_workflow import (  # noqa: F401 — fixture used by name
    CSV_PATH,
    mock_responses,
)


# ----------------------------------------------------------------------
# Fixture: app wired to temp registry with one tenant + a valid key
# ----------------------------------------------------------------------
@pytest.fixture
def client_and_key(temp_storage):
    reg = temp_storage["registry"]
    reg.create("acme", display_name="ACME Corp")
    reg.create("beta", display_name="Beta Inc")
    acme_key = reg.issue_key("acme", label="test")["plaintext"]
    beta_key = reg.issue_key("beta", label="test")["plaintext"]

    # Seed acme's CSV so /analyze without an upload has data
    src = CSV_PATH
    if src.exists():
        target = reg.transactions_csv("acme")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(src.read_bytes())

    from app.api.main import create_app
    app = create_app()
    return {
        "client": TestClient(app),
        "acme_key": acme_key,
        "beta_key": beta_key,
        "registry": reg,
    }


# ----------------------------------------------------------------------
# Auth required
# ----------------------------------------------------------------------
def test_analyze_requires_auth(client_and_key):
    c = client_and_key["client"]
    r = c.post("/api/v1/analyze", data={"question": "Why did revenue change?"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "auth_missing"


def test_analyze_rejects_unknown_key(client_and_key):
    c = client_and_key["client"]
    r = c.post(
        "/api/v1/analyze",
        data={"question": "Why did revenue change?"},
        headers={"Authorization": "Bearer bi_invalid_0000000000000000000"},
    )
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "auth_invalid_key"


# ----------------------------------------------------------------------
# Happy path — no upload, uses tenant's pre-provisioned CSV
# ----------------------------------------------------------------------
@pytest.mark.skipif(not CSV_PATH.exists(), reason="data/transactions.csv not found")
def test_analyze_runs_and_writes_report_into_tenant_dir(
    client_and_key, mock_responses  # noqa: F811
):
    c = client_and_key["client"]
    reg = client_and_key["registry"]

    r = c.post(
        "/api/v1/analyze",
        data={"question": "Why did revenue change in August 2026?"},
        headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tenant_id"] == "acme"
    assert body["uploaded_file"] is None
    assert body["error"] is None

    report_path = body.get("report_path")
    assert report_path, "report_path missing from response"
    expected_dir = reg.reports_dir("acme")
    assert Path(report_path).parent.resolve() == expected_dir.resolve()


# ----------------------------------------------------------------------
# Upload — lands in tenant's data dir, not shared uploads
# ----------------------------------------------------------------------
@pytest.mark.skipif(not CSV_PATH.exists(), reason="data/transactions.csv not found")
def test_upload_writes_to_tenant_data_dir(
    client_and_key, mock_responses  # noqa: F811
):
    c = client_and_key["client"]
    reg = client_and_key["registry"]

    csv_bytes = CSV_PATH.read_bytes()
    r = c.post(
        "/api/v1/analyze",
        data={"question": "Why did revenue change in August 2026?"},
        files={"file": ("uploaded.csv", io.BytesIO(csv_bytes), "text/csv")},
        headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["uploaded_file"] == "uploaded.csv"

    # Tenant's data dir has the file; beta's does not
    assert reg.transactions_csv("acme").exists()
    assert not reg.transactions_csv("beta").exists()


def test_non_csv_upload_rejected(client_and_key):
    c = client_and_key["client"]
    r = c.post(
        "/api/v1/analyze",
        data={"question": "q"},
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
    )
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "upload_not_csv"


def test_upload_too_large_returns_413(client_and_key, monkeypatch):
    """
    Cap is settings.max_upload_size_mb. Monkeypatch it to 0.001 MB
    (1 KB) so we don't allocate 100 MB in a test.
    """
    from config.settings import settings as _s
    monkeypatch.setattr(_s, "max_upload_size_mb", 0.001, raising=False)

    c = client_and_key["client"]
    big = b"x" * 2048  # 2 KB > 1 KB cap
    r = c.post(
        "/api/v1/analyze",
        data={"question": "q"},
        files={"file": ("big.csv", io.BytesIO(big), "text/csv")},
        headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "upload_too_large"


# ----------------------------------------------------------------------
# Cross-tenant isolation
# ----------------------------------------------------------------------
def test_beta_cannot_see_acme_upload(
    client_and_key, mock_responses  # noqa: F811
):
    """
    Upload as acme, then verify beta's data dir is untouched.
    """
    c = client_and_key["client"]
    reg = client_and_key["registry"]

    # Make a tiny valid CSV for the upload
    tiny = pd.DataFrame({
        "transaction_id": ["T1"], "date": ["2026-08-01"],
        "region": ["Region_A"], "product_id": ["P001"],
        "branch": ["Branch_A1"], "customer_segment": ["Regular"],
        "quantity": [1], "unit_price": [10.0], "discount": [0.0],
        "revenue": [10.0], "cost": [8.0], "profit": [2.0],
        "order_status": ["Completed"],
    }).to_csv(index=False).encode()

    r = c.post(
        "/api/v1/analyze",
        data={"question": "q"},
        files={"file": ("tiny.csv", io.BytesIO(tiny), "text/csv")},
        headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
    )
    # May 200 or 500 depending on the mock — we don't care about the
    # analysis outcome here, only that the file write happened in acme.
    acme_csv = reg.transactions_csv("acme")
    beta_csv = reg.transactions_csv("beta")
    assert acme_csv.exists()
    assert not beta_csv.exists()


def test_two_tenants_uploads_are_independent(
    client_and_key, mock_responses  # noqa: F811
):
    c = client_and_key["client"]
    reg = client_and_key["registry"]

    acme_data = b"transaction_id,date,revenue\nA1,2026-08-01,100\n"
    beta_data = b"transaction_id,date,revenue\nB1,2026-08-01,999\n"

    c.post("/api/v1/analyze",
           data={"question": "q"},
           files={"file": ("a.csv", io.BytesIO(acme_data), "text/csv")},
           headers={"Authorization": f"Bearer {client_and_key['acme_key']}"})
    c.post("/api/v1/analyze",
           data={"question": "q"},
           files={"file": ("b.csv", io.BytesIO(beta_data), "text/csv")},
           headers={"Authorization": f"Bearer {client_and_key['beta_key']}"})

    assert b"A1" in reg.transactions_csv("acme").read_bytes()
    assert b"B1" in reg.transactions_csv("beta").read_bytes()
    assert b"B1" not in reg.transactions_csv("acme").read_bytes()


# ----------------------------------------------------------------------
# Legacy routes are now gated (C3 flips Option A)
# ----------------------------------------------------------------------
def test_legacy_query_now_requires_auth(client_and_key):
    c = client_and_key["client"]
    r = c.post("/api/v1/query", json={"question": "q"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "auth_missing"


def test_legacy_query_with_valid_key_reaches_route(
    client_and_key, mock_responses  # noqa: F811
):
    """
    With a valid key, the route must NOT fail auth. Mock the pipeline
    so this test doesn't take minutes hitting a real LLM.
    """
    c = client_and_key["client"]
    r = c.post(
        "/api/v1/query",
        json={"question": "q"},
        headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
    )
    assert r.status_code not in (401, 403)


def test_legacy_query_with_files_now_requires_auth(client_and_key):
    c = client_and_key["client"]
    r = c.post("/api/v1/query-with-files", data={"question": "q"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "auth_missing"


# ----------------------------------------------------------------------
# Response shape
# ----------------------------------------------------------------------
@pytest.mark.skipif(not CSV_PATH.exists(), reason="data/transactions.csv not found")
def test_analyze_response_includes_tenant_and_upload_fields(
    client_and_key, mock_responses  # noqa: F811
):
    c = client_and_key["client"]
    r = c.post(
        "/api/v1/analyze",
        data={"question": "Why did revenue change in August 2026?"},
        headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
    )
    assert r.status_code == 200
    body = r.json()
    for field in ("tenant_id", "uploaded_file", "question", "report", "report_path"):
        assert field in body, f"response missing {field}"