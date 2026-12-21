"""
Async job endpoints (Phase C4).

    POST /api/v1/jobs          -> 202 {job_id, status, created_at}
    GET  /api/v1/jobs/{job_id} -> 200 {job_id, status, ..., result}
                                  404 if not found or not owned by caller

Auth: same Depends(get_current_tenant) as /analyze.
Uploads: same size cap + non-CSV rejection as /analyze; CSV is written
to the tenant's data dir at submit time, so the job has stable input
even if the tenant uploads a new CSV later.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.api.analysis import UploadTooLarge, _stream_upload_to_disk
from app.api.auth import AuthError, get_current_tenant
from app.api.job_store import job_store
from app.api.schemas import JobStatusResponse, JobSubmitResponse
from app.api.worker import worker
from app.tenancy import registry
from app.utils.logger import logger

router = APIRouter(tags=["jobs"])


@router.post("/jobs", response_model=JobSubmitResponse, status_code=202)
def submit_job(
    question: str = Form(...),
    file: UploadFile | None = File(default=None),
    tenant_id: str = Depends(get_current_tenant),
):
    uploaded_csv: str | None = None

    if file is not None and file.filename:
        name = Path(file.filename).name
        if not name.lower().endswith(".csv"):
            raise AuthError(
                "upload_not_csv",
                f"Only .csv uploads are accepted; got {name!r}",
                status=415,
            )
        target = registry.transactions_csv(tenant_id)
        try:
            _stream_upload_to_disk(file, target)
        except UploadTooLarge as e:
            raise AuthError(e.code, str(e), status=413) from e
        uploaded_csv = str(target)
        logger.info(f"[api.jobs] tenant={tenant_id} upload -> {target}")

    job = job_store.create_job(
        tenant_id=tenant_id,
        question=question,
        uploaded_csv=uploaded_csv,
    )
    worker.submit(job)

    return JobSubmitResponse(
        job_id=job["job_id"],
        status=job["status"],
        created_at=job["created_at"],
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(
    job_id: str,
    tenant_id: str = Depends(get_current_tenant),
):
    job = job_store.get_job(job_id)
    # Do not reveal that a job exists if it belongs to another tenant.
    if job is None or job["tenant_id"] != tenant_id:
        raise AuthError("job_not_found", f"Job {job_id!r} not found", status=404)

    return JobStatusResponse(
        job_id=job["job_id"],
        tenant_id=job["tenant_id"],
        status=job["status"],
        question=job["question"],
        created_at=job["created_at"],
        started_at=job.get("started_at"),
        finished_at=job.get("finished_at"),
        result=job.get("result"),
        error=job.get("error"),
    )