from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str
    use_database: bool = True


class QueryResponse(BaseModel):
    question: str
    intent: dict | None = None
    sql: str | None = None
    analysis: dict | None = None
    anomalies: dict | None = None
    root_causes: dict | None = None
    critique: dict | None = None
    charts: list[dict] = []
    report: str | None = None
    report_path: str | None = None
    trace: list[str] = []
    error: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    detail: list | dict | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorDetail


class AnalyzeResponse(QueryResponse):
    tenant_id: str
    uploaded_file: str | None = None


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    created_at: str


class JobStatusResponse(BaseModel):
    job_id: str
    tenant_id: str
    status: str
    question: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict | None = None
    error: str | None = None


# ---- Phase C5 additions ----

class ArtifactMeta(BaseModel):
    name: str
    size_bytes: int
    modified_at: float
    download_url: str


class ArtifactListResponse(BaseModel):
    items: list[ArtifactMeta]
    total: int
    limit: int
    offset: int