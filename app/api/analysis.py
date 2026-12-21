"""
Sync analysis endpoint (Phase C3).

POST /api/v1/analyze — the canonical authenticated analysis path.

Request (multipart/form-data):
    question    str   (required) — the natural-language question
    file        UploadFile (optional) — a CSV to analyze; if omitted,
                the tenant's pre-provisioned transactions.csv is used

Behavior:
  * Requires a valid Bearer key (Depends(get_current_tenant)).
  * If a CSV is uploaded it is written to the tenant's data dir
    (storage/tenants/<tid>/data/transactions.csv, or
    storage/../data/transactions.csv for the default tenant) — never
    to the shared uploads/ dir. Size cap enforced before writing.
  * Runs workflow.run(question=..., dataframe=..., tenant_id=...).
  * Returns a serialized response including tenant_id and the
    resolved report_path (which is tenant-scoped — asserted).

Sync: the call blocks until the pipeline finishes. 30–60s with the
local LLM. C4 will add the async job model for long runs.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.api.auth import get_current_tenant
from app.api.schemas import AnalyzeResponse
from app.orchestration.workflow import workflow
from app.tenancy import registry
from app.utils.logger import logger
from config.settings import settings

router = APIRouter(tags=["analysis"])

_CHUNK = 1024 * 1024  # 1 MiB


class UploadTooLarge(Exception):
    """Raised before any bytes hit disk when an upload exceeds the cap."""
    def __init__(self, got_mb: float, cap_mb: int):
        super().__init__(
            f"Upload is {got_mb:.1f} MB; max is {cap_mb} MB"
        )
        self.code = "upload_too_large"
        self.got_mb = got_mb
        self.cap_mb = cap_mb


def _stream_upload_to_disk(file: UploadFile, dest: Path) -> int:
    """
    Copy an UploadFile to dest in chunks, enforcing the size cap
    *before* the final bytes land. Returns the number of bytes written.
    Raises UploadTooLarge if the accumulated size exceeds the cap.
    """
    cap_bytes = settings.max_upload_size_mb * 1024 * 1024
    dest.parent.mkdir(parents=True, exist_ok=True)

    tmp = dest.with_suffix(dest.suffix + ".part")
    written = 0
    try:
        file.file.seek(0)
        with tmp.open("wb") as out:
            while True:
                chunk = file.file.read(_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > cap_bytes:
                    raise UploadTooLarge(written / 1e6, settings.max_upload_size_mb)
                out.write(chunk)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return written


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(
    question: str = Form(...),
    file: UploadFile | None = File(default=None),
    tenant_id: str = Depends(get_current_tenant),
) -> AnalyzeResponse:
    """
    Run the BI pipeline for the authenticated tenant.

    If `file` is provided: validate it's a CSV, enforce the size cap,
    write it to the tenant's data dir, load it as the analysis frame.
    If not: load the tenant's existing transactions.csv.

    Either way, workflow.run is called with the explicit tenant_id so
    the contextvar, the report dir, the chart dir, and the SQL guard
    all agree.
    """
    df: pd.DataFrame | None = None
    uploaded_name: str | None = None

    if file is not None and file.filename:
        uploaded_name = Path(file.filename).name  # strip any path component
        if not uploaded_name.lower().endswith(".csv"):
            from app.api.auth import AuthError  # reuse the envelope handler
            raise AuthError(
                "upload_not_csv",
                f"Only .csv uploads are accepted; got {uploaded_name!r}",
                status=415,
            )

        # Write to the TENANT's data dir — never the shared uploads/.
        target_csv = registry.transactions_csv(tenant_id)
        try:
            n_bytes = _stream_upload_to_disk(file, target_csv)
        except UploadTooLarge as e:
            from app.api.auth import AuthError as _AE
            raise _AE(e.code, str(e), status=413) from e

        logger.info(
            f"[api.analyze] tenant={tenant_id} uploaded {uploaded_name} "
            f"({n_bytes} bytes) -> {target_csv}"
        )
        df = pd.read_csv(target_csv, parse_dates=["date"])

    else:
        # No upload — use the tenant's pre-provisioned CSV, if any.
        target_csv = registry.transactions_csv(tenant_id)
        if target_csv.exists():
            df = pd.read_csv(target_csv, parse_dates=["date"])
        else:
            # No data — the pipeline can still run against a DB engine
            # or fail cleanly. Pass through; SQLAgent handles "no source".
            df = None

    state = workflow.run(
        question=question,
        dataframe=df,
        tenant_id=tenant_id,
    )

    # Assert report_path landed in the tenant's dir — this is the
    # tenant-scoping invariant C3 is specifically here to prove.
    report_path = state.get("report_path")
    if report_path:
        expected_dir = registry.reports_dir(tenant_id)
        actual_dir = Path(report_path).parent
        if actual_dir.resolve() != expected_dir.resolve():
            logger.error(
                f"[api.analyze] tenant={tenant_id} report_path={report_path} "
                f"expected under {expected_dir}"
            )
            raise RuntimeError(
                f"Report written outside tenant directory: {report_path}"
            )

    return _serialize(state, tenant_id, uploaded_name)


def _serialize(state: dict, tenant_id: str, uploaded_name: str | None) -> AnalyzeResponse:
    return AnalyzeResponse(
        tenant_id=tenant_id,
        uploaded_file=uploaded_name,
        question=state.get("question", ""),
        intent=state.get("intent"),
        sql=state.get("sql"),
        analysis=state.get("analysis"),
        anomalies=state.get("anomalies"),
        root_causes=state.get("root_causes"),
        critique=state.get("critique"),
        charts=state.get("charts", []),
        report=state.get("report"),
        report_path=state.get("report_path"),
        trace=state.get("trace", []),
        error=state.get("error"),
    )