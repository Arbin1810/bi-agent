"""
Legacy query routes (Phase C3: now require auth).

These routes are kept for backward compatibility with the pre-C3 API
contract. New callers should use POST /api/v1/analyze instead.

Both routes now:
  * require a valid Bearer key (Depends(get_current_tenant))
  * pass tenant_id explicitly to workflow.run

The /query-with-files route still writes uploaded files to
settings.uploads_dir (pre-C3 behavior), but the analysis runs under
the authenticated tenant — report/chart dirs are tenant-scoped.
"""

import shutil

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.api.auth import get_current_tenant
from app.api.schemas import QueryRequest, QueryResponse
from app.orchestration.workflow import workflow
from config.settings import settings

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query(
    req: QueryRequest,
    tenant_id: str = Depends(get_current_tenant),
):
    state = workflow.run(question=req.question, tenant_id=tenant_id)
    return _serialize(state)


@router.post("/query-with-files", response_model=QueryResponse)
async def query_with_files(
    question: str = Form(...),
    files: list[UploadFile] = File(default=[]),   # noqa: B008 — FastAPI dependency injection
    tenant_id: str = Depends(get_current_tenant),
):
    uploaded = []
    df_for_analysis = None

    for f in files:
        dest = settings.uploads_dir / f.filename
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        uploaded.append({"path": str(dest), "name": f.filename})

        # If CSV, load as dataframe for direct analysis
        if f.filename.lower().endswith(".csv") and df_for_analysis is None:
            df_for_analysis = pd.read_csv(dest)

    state = workflow.run(
        question=question,
        uploaded_files=uploaded,
        dataframe=df_for_analysis,
        tenant_id=tenant_id,
    )
    return _serialize(state)


def _serialize(state: dict) -> QueryResponse:
    return QueryResponse(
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