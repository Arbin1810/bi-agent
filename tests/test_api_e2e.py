"""
Phase C6 — end-to-end HTTP tests.

Same flow as scripts/verify_api.py, but as pytest tests so it runs
with the suite. Every pipeline-reaching test has mock_responses baked
in, so the whole file is fast.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.test_workflow import CSV_PATH, mock_responses  # noqa: F401


@pytest.fixture
def env(temp_storage):
    """Two tenants, each with a valid key; A seeded with the real CSV."""
    reg = temp_storage["registry"]
    reg.create("e2e-a", display_name="E2E A")
    reg.create("e2e-b", display_name="E2E B")
    key_a = reg.issue_key("e2e-a", label="e2e")["plaintext"]
    key_b = reg.issue_key("e2e-b", label="e2e")["plaintext"]

    if CSV_PATH.exists():
        target = reg.transactions_csv("e2e-a")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(CSV_PATH.read_bytes())

    from app.api.main import create_app
    return {
        "app": create_app(),
        "key_a": key_a,
        "key_b": key_b,
        "registry": reg,
    }


def _h(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


def _poll(c, key, job_id, timeout=15):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = c.get(f"/api/v1/jobs/{job_id}", headers=_h(key))
        assert r.status_code == 200, r.text
        last = r.json()
        if last["status"] in ("done", "failed"):
            return last
        time.sleep(0.2)
    pytest.fail(f"job {job_id} did not finish in {timeout}s; last={last}")


# ----------------------------------------------------------------------
# Full flow for tenant A
# ----------------------------------------------------------------------
@pytest.mark.skipif(not CSV_PATH.exists(), reason="data/transactions.csv missing")
def test_full_http_flow_acme_tenant(env, mock_responses):  # noqa: F811
    with TestClient(env["app"]) as c:
        # health
        assert c.get("/health").status_code == 200

        # auth
        r = c.get("/api/v1/tenants/me", headers=_h(env["key_a"]))
        assert r.status_code == 200
        assert r.json()["tenant_id"] == "e2e-a"

        # analyze
        r = c.post(
            "/api/v1/analyze",
            data={"question": "Why did revenue change in August 2026?"},
            headers=_h(env["key_a"]),
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["tenant_id"] == "e2e-a"
        rp = body["report_path"]
        assert Path(rp).parent.resolve() == env["registry"].reports_dir("e2e-a").resolve()

        # job (async)
        r = c.post(
            "/api/v1/jobs",
            data={"question": "Why did revenue change in August 2026?"},
            headers=_h(env["key_a"]),
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        final = _poll(c, env["key_a"], job_id)
        assert final["status"] == "done", final

        # list + download reports
        r = c.get("/api/v1/reports", headers=_h(env["key_a"]))
        assert r.status_code == 200
        items = r.json()["items"]
        assert len(items) >= 1

        first = items[0]
        r = c.get(f"/api/v1/reports/{first['name']}", headers=_h(env["key_a"]))
        assert r.status_code == 200
        assert len(r.content) > 0
        assert "attachment" in r.headers.get("content-disposition", "").lower()

        # download bytes match disk
        disk = (env["registry"].reports_dir("e2e-a") / first["name"]).read_bytes()
        assert r.content == disk


# ----------------------------------------------------------------------
# Two-tenant isolation over the HTTP surface
# ----------------------------------------------------------------------
@pytest.mark.skipif(not CSV_PATH.exists(), reason="data/transactions.csv missing")
def test_two_tenant_isolation_over_http(env, mock_responses):  # noqa: F811
    with TestClient(env["app"]) as c:
        # A runs analysis, producing a report
        r = c.post(
            "/api/v1/analyze",
            data={"question": "Why did revenue change in August 2026?"},
            headers=_h(env["key_a"]),
        )
        assert r.status_code == 200
        report_name = Path(r.json()["report_path"]).name

        # A sees its own report
        r = c.get("/api/v1/reports", headers=_h(env["key_a"]))
        a_names = {i["name"] for i in r.json()["items"]}
        assert report_name in a_names

        # B does not see A's report
        r = c.get("/api/v1/reports", headers=_h(env["key_b"]))
        b_names = {i["name"] for i in r.json()["items"]}
        assert report_name not in b_names

        # B cannot download A's report → 404
        r = c.get(f"/api/v1/reports/{report_name}", headers=_h(env["key_b"]))
        assert r.status_code == 404


# ----------------------------------------------------------------------
# Traversal defense through the full stack
# ----------------------------------------------------------------------
def test_traversal_rejected_over_http(env):
    with TestClient(env["app"]) as c:
        for bad in (
            "..%2F..%2Fetc%2Fpasswd",
            "....//....//etc/passwd",
            "..\\..\\windows\\system32",
        ):
            r = c.get(f"/api/v1/reports/{bad}", headers=_h(env["key_a"]))
            assert r.status_code in (400, 404, 415, 422), (
                f"{bad} returned {r.status_code}"
            )


# ----------------------------------------------------------------------
# Error envelope consistent across all endpoints
# ----------------------------------------------------------------------
def test_error_envelope_consistent_across_endpoints(env):
    with TestClient(env["app"]) as c:
        # 401 — missing auth
        r = c.get("/api/v1/reports")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth_missing"

        # 404 — unknown report (with valid auth)
        r = c.get("/api/v1/reports/nope.md", headers=_h(env["key_a"]))
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "artifact_not_found"

        # 415 — wrong extension
        r = c.get("/api/v1/reports/foo.txt", headers=_h(env["key_a"]))
        assert r.status_code == 415
        assert r.json()["error"]["code"] == "artifact_unsupported_type"

        # Every envelope has a request_id
        for resp in (
            c.get("/api/v1/reports"),
            c.get("/api/v1/reports/nope.md", headers=_h(env["key_a"])),
        ):
            assert "request_id" in resp.json()["error"]


# ----------------------------------------------------------------------
# Worker shutdown is clean after a completed job
# ----------------------------------------------------------------------
@pytest.mark.skipif(not CSV_PATH.exists(), reason="data/transactions.csv missing")
def test_worker_shutdown_is_clean(env, mock_responses):  # noqa: F811
    """
    Submit a job, poll to completion, exit TestClient's context. The
    lifespan shutdown runs worker.shutdown() — with no in-flight jobs,
    it must return immediately (no hang).
    """
    import time as _time
    start = _time.perf_counter()
    with TestClient(env["app"]) as c:
        r = c.post(
            "/api/v1/jobs",
            data={"question": "q"},
            headers=_h(env["key_a"]),
        )
        job_id = r.json()["job_id"]
        final = _poll(c, env["key_a"], job_id)
        assert final["status"] == "done"
    # Exiting the with block ran lifespan shutdown. It should be fast.
    elapsed = _time.perf_counter() - start
    assert elapsed < 15, f"shutdown took too long: {elapsed:.1f}s"