"""
Phase C5 — artifact download endpoint tests.

Most artifact tests pre-create files in the temp storage tree and
download them — no pipeline run, no LLM. Fast.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client_and_key(temp_storage):
    reg = temp_storage["registry"]
    reg.create("acme", display_name="ACME Corp")
    reg.create("beta", display_name="Beta Inc")
    acme_key = reg.issue_key("acme", label="test")["plaintext"]
    beta_key = reg.issue_key("beta", label="test")["plaintext"]

    from app.api.main import create_app
    return {
        "app": create_app(),
        "acme_key": acme_key,
        "beta_key": beta_key,
        "registry": reg,
    }


def _client(ctx):
    return TestClient(ctx["app"])


def _seed_report(reg, tenant: str, name: str, content: bytes = b"# report\n") -> Path:
    p = reg.reports_dir(tenant) / name
    p.write_bytes(content)
    return p


def _seed_chart(reg, tenant: str, name: str, content: bytes = b"\x89PNG\r\n\x1a\n") -> Path:
    p = reg.charts_dir(tenant) / name
    p.write_bytes(content)
    return p


# ----------------------------------------------------------------------
# Auth
# ----------------------------------------------------------------------
def test_list_reports_requires_auth(client_and_key):
    with _client(client_and_key) as c:
        r = c.get("/api/v1/reports")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth_missing"


def test_download_report_requires_auth(client_and_key):
    with _client(client_and_key) as c:
        r = c.get("/api/v1/reports/anything.md")
        assert r.status_code == 401


# ----------------------------------------------------------------------
# List reports
# ----------------------------------------------------------------------
def test_list_reports_empty(client_and_key):
    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/reports",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["items"] == []
        assert body["total"] == 0


def test_list_reports_returns_tenant_files_only(client_and_key):
    reg = client_and_key["registry"]
    _seed_report(reg, "acme", "report_20260801_120000.md", b"# a1\n")
    _seed_report(reg, "acme", "report_20260802_120000.md", b"# a2\n")
    _seed_report(reg, "beta", "report_beta_only.md", b"# b1\n")

    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/reports",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        body = r.json()
        assert body["total"] == 2
        names = {i["name"] for i in body["items"]}
        assert names == {"report_20260801_120000.md", "report_20260802_120000.md"}
        assert "report_beta_only.md" not in names


def test_list_reports_ignores_non_md_files(client_and_key):
    reg = client_and_key["registry"]
    _seed_report(reg, "acme", "report_ok.md", b"# ok\n")
    (reg.reports_dir("acme") / "notes.txt").write_text("not a report")

    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/reports",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        body = r.json()
        names = {i["name"] for i in body["items"]}
        assert names == {"report_ok.md"}


def test_list_reports_pagination(client_and_key):
    reg = client_and_key["registry"]
    for i in range(5):
        _seed_report(reg, "acme", f"report_{i:02d}.md", f"# {i}\n".encode())

    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/reports?limit=2&offset=0",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        body = r.json()
        assert body["total"] == 5
        assert len(body["items"]) == 2
        assert body["limit"] == 2
        assert body["offset"] == 0

        r2 = c.get(
            "/api/v1/reports?limit=2&offset=2",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        body2 = r2.json()
        assert len(body2["items"]) == 2
        assert body2["offset"] == 2


def test_list_reports_limit_bounds(client_and_key):
    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/reports?limit=999",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 422  # > 200 upper bound

        r2 = c.get(
            "/api/v1/reports?limit=0",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r2.status_code == 422


# ----------------------------------------------------------------------
# Download report
# ----------------------------------------------------------------------
def test_download_report_returns_content(client_and_key):
    reg = client_and_key["registry"]
    _seed_report(reg, "acme", "report_test.md", b"# Hello\ncontent here\n")

    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/reports/report_test.md",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 200
        assert r.content == b"# Hello\ncontent here\n"
        assert "text/markdown" in r.headers["content-type"]
        # Content-Disposition with filename
        cd = r.headers.get("content-disposition", "")
        assert "report_test.md" in cd


def test_download_report_404_when_missing(client_and_key):
    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/reports/missing.md",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "artifact_not_found"


def test_download_other_tenants_report_is_404(client_and_key):
    reg = client_and_key["registry"]
    _seed_report(reg, "acme", "acme_only.md", b"# secret\n")

    with _client(client_and_key) as c:
        # acme key → acme's dir has the file
        r = c.get(
            "/api/v1/reports/acme_only.md",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 200

        # beta key → beta's dir does NOT have the file
        r2 = c.get(
            "/api/v1/reports/acme_only.md",
            headers={"Authorization": f"Bearer {client_and_key['beta_key']}"},
        )
        assert r2.status_code == 404


# ----------------------------------------------------------------------
# Path traversal defenses
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bad_name", [
    "..%2F..%2Fetc%2Fpasswd",
    "....//....//etc/passwd",
    "..\\..\\windows\\system32",
    "report name.md",       # space
    "report/slash.md",
    "report<gt>.md",
    "-",                    # too short but still regex-pass; rejected by ext check
    ".md",                  # hidden file, but name alone; safe regex but no stem
])
def test_download_rejects_unsafe_names(client_and_key, bad_name):
    with _client(client_and_key) as c:
        r = c.get(
            f"/api/v1/reports/{bad_name}",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        # 400 (invalid name) or 404 (route didn't match) — never 200
        assert r.status_code in (400, 404, 415, 422)
        if r.status_code != 404:
            assert "error" in r.json()


def test_download_rejects_non_md_extension(client_and_key):
    reg = client_and_key["registry"]
    # Write a .txt file into the reports dir — the download endpoint
    # should reject it by extension whitelist
    (reg.reports_dir("acme") / "not_a_report.txt").write_text("hi")

    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/reports/not_a_report.txt",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 415
        assert r.json()["error"]["code"] == "artifact_unsupported_type"


# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------
def test_list_charts_returns_only_charts(client_and_key):
    reg = client_and_key["registry"]
    _seed_chart(reg, "acme", "ts_20260801.png")
    _seed_chart(reg, "acme", "bar_20260801.png")
    _seed_report(reg, "acme", "report_x.md")

    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/charts",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        body = r.json()
        assert body["total"] == 2
        names = {i["name"] for i in body["items"]}
        assert names == {"ts_20260801.png", "bar_20260801.png"}
        assert "report_x.md" not in names


def test_download_chart_returns_png(client_and_key):
    reg = client_and_key["registry"]
    _seed_chart(reg, "acme", "ts_20260801.png", b"\x89PNG\r\n\x1a\nfake")

    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/charts/ts_20260801.png",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 200
        assert r.content.startswith(b"\x89PNG")
        assert r.headers["content-type"] == "image/png"


def test_download_chart_rejects_non_png(client_and_key):
    reg = client_and_key["registry"]
    (reg.charts_dir("acme") / "evil.html").write_text("<script>alert(1)</script>")

    with _client(client_and_key) as c:
        r = c.get(
            "/api/v1/charts/evil.html",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 415


def test_chart_isolation_between_tenants(client_and_key):
    reg = client_and_key["registry"]
    _seed_chart(reg, "acme", "acme_ts.png", b"\x89PNG\r\n\x1a\nacme")

    with _client(client_and_key) as c:
        # acme can download
        r = c.get(
            "/api/v1/charts/acme_ts.png",
            headers={"Authorization": f"Bearer {client_and_key['acme_key']}"},
        )
        assert r.status_code == 200
        assert r.content.endswith(b"acme")

        # beta cannot
        r2 = c.get(
            "/api/v1/charts/acme_ts.png",
            headers={"Authorization": f"Bearer {client_and_key['beta_key']}"},
        )
        assert r2.status_code == 404