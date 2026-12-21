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


# ---- Phase C1 additions ----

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