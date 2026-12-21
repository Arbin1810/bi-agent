"""
Phase C6 verifier — end-to-end HTTP surface check.

Provisions two tenants, seeds one with the real CSV, mocks the LLM,
and drives the full request stack through FastAPI's TestClient:

  1.  GET  /health                                     -> 200
  2.  GET  /api/v1/tenants/me          (tenant A key) -> A
  3.  GET  /api/v1/tenants/me          (no key)      -> 401
  4.  POST /api/v1/analyze             (A key)       -> 200, report in A's dir
  5.  POST /api/v1/jobs                (A key)       -> 202, poll -> done
  6.  GET  /api/v1/reports             (A key)       -> sees A's reports
  7.  GET  /api/v1/reports/{name}      (A key)       -> content matches disk
  8.  GET  /api/v1/reports             (B key)       -> empty (no A leak)
  9.  GET  /api/v1/reports/{name}      (B key)       -> 404 (cross-tenant)
 10.  GET  /api/v1/charts              (A key)       -> list of PNGs
 11.  GET  /api/v1/charts/{name}       (A key)       -> starts with PNG magic
 12.  GET  /api/v1/reports/..%2F..%2Fetc%2Fpasswd    -> 400/404 (traversal)

Exits 0 if every check passes; 1 otherwise. Idempotent: tenants are
provisioned with a deterministic suffix and their data dirs are
re-seeded each run.

Run from project root:
    python scripts/verify_api.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.tenancy import registry
from tests.test_workflow import mock_responses as _mock_responses_fixture  # noqa: F401

ROOT = _PROJECT_ROOT
CSV_PATH = ROOT / "data" / "transactions.csv"

TENANT_A = "api-e2e-a"
TENANT_B = "api-e2e-b"

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"[{status}] {name}{suffix}")
    if not ok:
        failures.append(name)


def _apply_mock(llm):
    """
    Install the same canned LLM responses used by test_workflow.py.
    Returns a restore function.
    """
    from tests import test_workflow as tw

    orig_json = llm.complete_json
    orig_comp = llm.complete

    def _complete_json(prompt, system="", temperature=0.1):
        p = prompt.lower()
        if "intent classification" in p:
            return dict(tw.INTENT_RESPONSE)
        if "planning agent" in p:
            return dict(tw.PLANNER_RESPONSE)
        if "expert sql analyst" in p:
            return dict(tw.SQL_RESPONSE)
        if "senior business analyst" in p:
            return dict(tw.ANALYSIS_RESPONSE)
        if "anomaly detection expert" in p:
            return dict(tw.ANOMALY_RESPONSE)
        if "root cause analysis expert" in p:
            return dict(tw.ROOT_CAUSE_RESPONSE)
        if "critic agent" in p:
            return dict(tw.CRITIC_RESPONSE)
        return {}

    def _complete(prompt, system="", temperature=0.1, max_tokens=4096):
        return tw.REPORT_MARKDOWN

    llm.complete_json = _complete_json
    llm.complete = _complete

    def restore():
        llm.complete_json = orig_json
        llm.complete = orig_comp

    return restore


def main() -> int:
    if not CSV_PATH.exists():
        print(f"[FAIL] source CSV missing: {CSV_PATH}")
        return 1

    # ------------------------------------------------------------------
    # Provision two tenants + keys + seed A's CSV
    # ------------------------------------------------------------------
    for tid, display in ((TENANT_A, "API E2E A"), (TENANT_B, "API E2E B")):
        registry.create(tid, display_name=display)
        registry.update_config(tid, {})

    key_a = registry.issue_key(TENANT_A, label="verify")["plaintext"]
    key_b = registry.issue_key(TENANT_B, label="verify")["plaintext"]

    # Seed A with the real CSV; clear B's
    a_csv = registry.transactions_csv(TENANT_A)
    a_csv.parent.mkdir(parents=True, exist_ok=True)
    a_csv.write_bytes(CSV_PATH.read_bytes())
    b_csv = registry.transactions_csv(TENANT_B)
    if b_csv.exists():
        b_csv.unlink()

    print(f"Tenant A: {TENANT_A}  key={key_a[:12]}...")
    print(f"Tenant B: {TENANT_B}  key={key_b[:12]}...")
    print()

    # ------------------------------------------------------------------
    # Install the LLM mock for the whole script
    # ------------------------------------------------------------------
    from app.llm.client import llm
    restore = _apply_mock(llm)

    try:
        app = create_app()
        with TestClient(app) as c:
            headers_a = {"Authorization": f"Bearer {key_a}"}
            headers_b = {"Authorization": f"Bearer {key_b}"}

            # 1. Health
            r = c.get("/health")
            check("GET /health -> 200", r.status_code == 200, f"status={r.status_code}")

            # 2. Tenant A /me
            r = c.get("/api/v1/tenants/me", headers=headers_a)
            check(
                "GET /tenants/me (A) -> tenant A",
                r.status_code == 200 and r.json().get("tenant_id") == TENANT_A,
                f"status={r.status_code}",
            )

            # 3. No key -> 401
            r = c.get("/api/v1/tenants/me")
            check("GET /tenants/me (no key) -> 401", r.status_code == 401)

            # 4. Sync /analyze for A
            r = c.post(
                "/api/v1/analyze",
                data={"question": "Why did revenue change in August 2026?"},
                headers=headers_a,
            )
            analyze_ok = r.status_code == 200
            check("POST /analyze (A) -> 200", analyze_ok, f"status={r.status_code}")
            if analyze_ok:
                body = r.json()
                rp = body.get("report_path")
                expected_dir = registry.reports_dir(TENANT_A)
                check(
                    "analyze report_path under A's reports dir",
                    rp is not None and Path(rp).parent.resolve() == expected_dir.resolve(),
                    f"report_path={rp}",
                )
                report_name = Path(rp).name if rp else None
            else:
                report_name = None

            # 5. Async job for A
            r = c.post(
                "/api/v1/jobs",
                data={"question": "Why did revenue change in August 2026?"},
                headers=headers_a,
            )
            submit_ok = r.status_code == 202
            check("POST /jobs (A) -> 202", submit_ok, f"status={r.status_code}")
            job_id = r.json().get("job_id") if submit_ok else None

            final_job = None
            if job_id:
                deadline = time.time() + 15
                while time.time() < deadline:
                    rr = c.get(f"/api/v1/jobs/{job_id}", headers=headers_a)
                    if rr.status_code == 200 and rr.json().get("status") in ("done", "failed"):
                        final_job = rr.json()
                        break
                    time.sleep(0.2)
                check(
                    "job reaches done",
                    final_job is not None and final_job.get("status") == "done",
                    f"status={final_job.get('status') if final_job else 'timeout'}",
                )

            # 6. List reports for A
            r = c.get("/api/v1/reports", headers=headers_a)
            a_reports = r.json().get("items", []) if r.status_code == 200 else []
            check(
                "GET /reports (A) returns A's reports",
                r.status_code == 200 and len(a_reports) >= 1,
                f"count={len(a_reports)}",
            )

            # 7. Download first report for A
            if a_reports:
                name = a_reports[0]["name"]
                r = c.get(f"/api/v1/reports/{name}", headers=headers_a)
                ok = r.status_code == 200 and len(r.content) > 0
                has_cd = "attachment" in r.headers.get("content-disposition", "").lower()
                check(
                    "GET /reports/{name} (A) -> content + attachment",
                    ok and has_cd,
                    f"status={r.status_code} bytes={len(r.content)}",
                )

                # Content matches disk
                disk = (registry.reports_dir(TENANT_A) / name).read_bytes()
                check(
                    "report download bytes match disk",
                    r.content == disk,
                    f"disk_bytes={len(disk)}",
                )

            # 8. List reports for B — should be empty (no cross-tenant leak)
            r = c.get("/api/v1/reports", headers=headers_b)
            b_reports = r.json().get("items", []) if r.status_code == 200 else []
            check(
                "GET /reports (B) is empty — no leak of A's reports",
                r.status_code == 200 and len(b_reports) == 0,
                f"count={len(b_reports)}",
            )

            # 9. B tries to fetch one of A's reports -> 404
            if report_name:
                r = c.get(f"/api/v1/reports/{report_name}", headers=headers_b)
                check(
                    "GET /reports/{A-only} (B) -> 404",
                    r.status_code == 404,
                    f"status={r.status_code}",
                )

            # 10. Charts list for A
            r = c.get("/api/v1/charts", headers=headers_a)
            a_charts = r.json().get("items", []) if r.status_code == 200 else []
            check(
                "GET /charts (A) -> list non-empty",
                r.status_code == 200 and len(a_charts) >= 1,
                f"count={len(a_charts)}",
            )

            # 11. Download a chart, verify PNG magic
            if a_charts:
                chart_name = a_charts[0]["name"]
                r = c.get(f"/api/v1/charts/{chart_name}", headers=headers_a)
                is_png = r.status_code == 200 and r.content.startswith(b"\x89PNG")
                check(
                    "GET /charts/{name} (A) -> PNG bytes",
                    is_png,
                    f"status={r.status_code} first4={r.content[:4]!r}",
                )

            # 12. Traversal attempt
            r = c.get(
                "/api/v1/reports/..%2F..%2Fetc%2Fpasswd",
                headers=headers_a,
            )
            check(
                "traversal attempt rejected",
                r.status_code in (400, 404, 415, 422),
                f"status={r.status_code}",
            )

    finally:
        restore()

    # ------------------------------------------------------------------
    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL API CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())