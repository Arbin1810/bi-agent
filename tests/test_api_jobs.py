"""
Phase C4 — async job endpoint tests.

Every pipeline-reaching test has mock_responses baked in AND polls
until job completion — so the mock stays active during the whole
worker run, and shutdown sees zero in-flight jobs.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.test_workflow import CSV_PATH, mock_responses  # noqa: F401


@pytest.fixture
def client_and_key(temp_storage):
    reg = temp_storage["registry"]
    reg.create("acme", display_name="ACME Corp")
    reg.create("beta", display_name="Beta Inc")
    acme_key = reg.issue_key("acme", label="test")["plaintext"]
    beta_key = reg.issue_key("beta", label="test")["plaintext"]

    if CSV_PATH.exists():
        target = reg.transactions_csv("acme")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(CSV_PATH.read_bytes())

    from app.api.main import create_app
    # Use the `with` block so lifespan shutdown runs after the test.
    return {
        "app": create_app(),
        "acme_key": acme_key,
        "beta_key": beta_key,
        "registry": reg,
        "job_store": temp_storage["job_store"],
    }


def _client(ctx):
    return TestClient(ctx["app"])


def _poll_until_done(client, key, job_id, timeout=15):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = client.get(
            f"/api/v1/jobs/{job_id}",
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r.status_code == 200, r.text
        last = r.json()
        if last["status"] in ("done", "failed"):
            return last
        time.sleep(0.2)
    pytest.fail(f"job {job_id} did not finish in {timeout}s; last={last}")


# ----------------------------------------------------------------------
# Auth
# ----------------------------------------------------------------------
def test_submit_requires_auth(client_and_key):
    with _client(client_and_key) as c:
        r = c.post("/api/v1/jobs", data={"question": "q"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth_missing"


def test_get_job_requires_auth(client_and_key):
    with _client(client_and_key) as c:
        r = c.get("/api/v1/jobs/does-not-exist")
        assert r.status_code == 401


# ----------------------------------------------------------------------
# Submit → poll → done
# ----------------------------------------------------------------------
@pytest.mark.skipif(not CSV_PATH.exists(), reason="data/transactions.csv missing")
def test_submit_and_poll_until_done(client_and_key, mock_responses):  # noqa: F811
    with _client(client_and_key) as c:
        r = c.post(
            "/api/v1/jobs",
            data={"question": "Why did revenue change in August 2026?"},
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 202, r.text
        body = r.json()
        assert body["status"] == "queued"
        job_id = body["job_id"]

        final = _poll_until_done(c, client_and_key["acme_key"], job_id)
        assert final["status"] == "done", final
        assert final["result"] is not None
        assert final["result"]["tenant_id"] == "acme"

        # Report path must be under acme's reports dir — the C4-specific
        # invariant (contextvar reached the worker thread).
        rp = final["result"].get("report_path")
        assert rp, "report_path missing in job result"
        assert Path(rp).parent.resolve() == client_and_key["registry"].reports_dir("acme").resolve()


# ----------------------------------------------------------------------
# Cross-tenant
# ----------------------------------------------------------------------
def test_get_job_for_other_tenant_returns_404(client_and_key, mock_responses):  # noqa: F811
    with _client(client_and_key) as c:
        r = c.post(
            "/api/v1/jobs",
            data={"question": "q"},
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        job_id = r.json()["job_id"]
        # Wait until done so we don't leave an in-flight job at shutdown
        _poll_until_done(c, client_and_key["acme_key"], job_id)

        # Beta tries to fetch acme's job → 404, not 403
        r2 = c.get(
            f"/api/v1/jobs/{job_id}",
            headers={"Authorization": f"Bearer {client_and_key['beta_key']}"},
        )
        assert r2.status_code == 404
        assert r2.json()["error"]["code"] == "job_not_found"


# ----------------------------------------------------------------------
# Upload inside a job
# ----------------------------------------------------------------------
def test_job_with_upload_writes_to_tenant_dir(client_and_key, mock_responses):  # noqa: F811
    with _client(client_and_key) as c:
        csv_bytes = b"transaction_id,date,region,product_id,branch,customer_segment,quantity,unit_price,discount,revenue,cost,profit,order_status\nT1,2026-08-01,Region_A,P001,Branch_A1,Regular,1,10.0,0.0,10.0,8.0,2.0,Completed\n"
        r = c.post(
            "/api/v1/jobs",
            data={"question": "q"},
            files={"file": ("upload.csv", io.BytesIO(csv_bytes), "text/csv")},
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        _poll_until_done(c, client_and_key["acme_key"], job_id, timeout=20)

        # Upload landed in acme's data dir, not beta's
        assert client_and_key["registry"].transactions_csv("acme").exists()
        assert not client_and_key["registry"].transactions_csv("beta").exists()


def test_non_csv_upload_to_job_rejected(client_and_key):
    with _client(client_and_key) as c:
        r = c.post(
            "/api/v1/jobs",
            data={"question": "q"},
            files={"file": ("notes.txt", io.BytesIO(b"hi"), "text/plain")},
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 415
        assert r.json()["error"]["code"] == "upload_not_csv"


# ----------------------------------------------------------------------
# Job store
# ----------------------------------------------------------------------
def test_job_store_records_all_fields(temp_storage):
    jstore = temp_storage["job_store"]
    job = jstore.create_job(tenant_id="acme", question="q", uploaded_csv=None)
    assert job["status"] == "queued"
    assert job["started_at"] is None
    assert job["finished_at"] is None

    jstore.mark_running(job["job_id"])
    j = jstore.get_job(job["job_id"])
    assert j["status"] == "running"
    assert j["started_at"]

    jstore.mark_done(job["job_id"], {"result_key": "val"})
    j = jstore.get_job(job["job_id"])
    assert j["status"] == "done"
    assert j["result"] == {"result_key": "val"}


def test_job_store_marks_failed(temp_storage):
    jstore = temp_storage["job_store"]
    job = jstore.create_job("acme", "q")
    jstore.mark_failed(job["job_id"], "boom")
    j = jstore.get_job(job["job_id"])
    assert j["status"] == "failed"
    assert j["error"] == "boom"


def test_job_store_lists_by_tenant(temp_storage):
    jstore = temp_storage["job_store"]
    jstore.create_job("acme", "q1")
    jstore.create_job("acme", "q2")
    jstore.create_job("beta", "q3")
    assert len(jstore.list_jobs("acme")) == 2
    assert len(jstore.list_jobs("beta")) == 1


# ----------------------------------------------------------------------
# Invalid / missing job
# ----------------------------------------------------------------------
def test_get_unknown_job_returns_404(client_and_key):
    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/jobs/no-such-job",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "job_not_found"


# ----------------------------------------------------------------------
# Response shape
# ----------------------------------------------------------------------
def test_job_response_has_expected_fields(client_and_key, mock_responses):  # noqa: F811
    with _client(client_and_key) as c:
        r = c.post(
            "/api/v1/jobs",
            data={"question": "q"},
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        job_id = r.json()["job_id"]
        final = _poll_until_done(c, client_and_key["acme_key"], job_id)
        for field in ("job_id", "tenant_id", "status", "question", "created_at"):
            assert field in final


# ----------------------------------------------------------------------
# Submit response shape
# ----------------------------------------------------------------------
def test_submit_returns_202_and_job_id(client_and_key, mock_responses):  # noqa: F811
    with _client(client_and_key) as c:
        r = c.post(
            "/api/v1/jobs",
            data={"question": "q"},
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 202
        body = r.json()
        assert set(body.keys()) == {"job_id", "status", "created_at"}
        assert body["status"] == "queued"
        assert body["job_id"]
        # Wait so teardown sees no in-flight job
        _poll_until_done(c, client_and_key["acme_key"], body["job_id"])
    