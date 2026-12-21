"""
Async job worker (Phase C4).

A module-level singleton with a ThreadPoolExecutor(4). Each job runs
workflow.run(..., tenant_id=...) inside a tenant_scope — CRITICAL:
the tenant scope is entered INSIDE the worker thread, not around
worker.submit(), because contextvars do not propagate across
ThreadPoolExecutor boundaries.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from app.api.analysis import _serialize
from app.api.job_store import job_store
from app.orchestration.workflow import workflow
from app.tenancy import tenant_scope
from app.utils.logger import logger


class JobWorker:
    def __init__(self, max_workers: int = 4):
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="bi-job"
        )
        self._shutdown = False

    def submit(self, job: dict) -> None:
        if self._shutdown:
            logger.warning(f"[worker] submit after shutdown; job {job['job_id']} rejected")
            job_store.mark_failed(job["job_id"], "worker shutting down")
            return
        self._pool.submit(self._run_job, job)

    def _run_job(self, job: dict) -> None:
        job_id = job["job_id"]
        tenant_id = job["tenant_id"]
        logger.info(f"[worker] start job {job_id} for tenant {tenant_id}")
        job_store.mark_running(job_id)

        try:
            with tenant_scope(tenant_id):
                # Use the uploaded CSV if the job carried one; otherwise
                # fall back to the tenant's pre-provisioned transactions.csv,
                # exactly like /analyze does.
                from app.tenancy import registry as _registry
                csv_path = job.get("uploaded_csv")
                if not csv_path:
                    candidate = _registry.transactions_csv(tenant_id)
                    csv_path = str(candidate) if candidate.exists() else None

                df = None
                if csv_path and Path(csv_path).exists():
                    df = pd.read_csv(csv_path, parse_dates=["date"])

                state = workflow.run(
                    question=job["question"],
                    dataframe=df,
                    tenant_id=tenant_id,
                )

                result = _serialize(state, tenant_id, None)
                job_store.mark_done(job_id, result.model_dump())
                logger.info(f"[worker] done job {job_id} status=done")

        except Exception as e:  # noqa: BLE001 — worker boundary
            logger.exception(f"[worker] job {job_id} failed")
            job_store.mark_failed(job_id, f"{type(e).__name__}: {e}")

    def shutdown(self, timeout: float = 30.0) -> None:
        """Wait for in-flight jobs, then stop accepting new work."""
        self._shutdown = True
        logger.info(f"[worker] shutdown requested (timeout={timeout}s)")
        try:
            self._pool.shutdown(wait=True, cancel_futures=False)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[worker] shutdown error: {e}")


worker = JobWorker()