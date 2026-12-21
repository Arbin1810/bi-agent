"""
SQLite job store (Phase C4).

Backed by storage/jobs.db (same dir as tenants.db), SQLAlchemy core
— no new deps. Every method takes a plain dict or scalar; the schema
is one table.

    job_id       TEXT PK      uuid4 hex[:16]
    tenant_id    TEXT         which tenant owns the job
    status       TEXT         queued | running | done | failed
    question     TEXT
    created_at   TEXT         microsecond ISO
    started_at   TEXT         NULL until running
    finished_at  TEXT         NULL until done/failed
    result_json  TEXT         serialized AnalyzeResponse (or NULL)
    error        TEXT         error string (or NULL)
    uploaded_csv TEXT         path of the CSV used (or NULL)
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    Column,
    Index,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

from config.settings import settings


def _iso() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class JobStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (Path(settings.storage_path) / "jobs.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(f"sqlite:///{self.db_path}")
        self._metadata = MetaData()
        self._jobs = Table(
            "jobs", self._metadata,
            Column("job_id", String(32), primary_key=True),
            Column("tenant_id", String(64), nullable=False),
            Column("status", String(16), nullable=False, default="queued"),
            Column("question", Text, nullable=False),
            Column("created_at", String(32), nullable=False),
            Column("started_at", String(32), nullable=True),
            Column("finished_at", String(32), nullable=True),
            Column("result_json", Text, nullable=True),
            Column("error", Text, nullable=True),
            Column("uploaded_csv", Text, nullable=True),
            Index("idx_jobs_tenant_created", "tenant_id", "created_at"),
        )
        self._metadata.create_all(self.engine)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def create_job(
        self,
        tenant_id: str,
        question: str,
        uploaded_csv: str | None = None,
    ) -> dict:
        job_id = uuid.uuid4().hex[:16]
        row = {
            "job_id": job_id,
            "tenant_id": tenant_id,
            "status": "queued",
            "question": question,
            "created_at": _iso(),
            "started_at": None,
            "finished_at": None,
            "result_json": None,
            "error": None,
            "uploaded_csv": uploaded_csv,
        }
        with self.engine.begin() as conn:
            conn.execute(insert(self._jobs).values(**row))
        return self._row_to_dict(row)

    def mark_running(self, job_id: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(self._jobs)
                .where(self._jobs.c.job_id == job_id)
                .values(status="running", started_at=_iso())
            )

    def mark_done(self, job_id: str, result: dict) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(self._jobs)
                .where(self._jobs.c.job_id == job_id)
                .values(
                    status="done",
                    finished_at=_iso(),
                    result_json=json.dumps(result, default=str),
                )
            )

    def mark_failed(self, job_id: str, error: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(self._jobs)
                .where(self._jobs.c.job_id == job_id)
                .values(status="failed", finished_at=_iso(), error=error)
            )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def get_job(self, job_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self._jobs).where(self._jobs.c.job_id == job_id)
            ).mappings().first()
        return self._row_to_dict(row) if row else None

    def list_jobs(self, tenant_id: str, limit: int = 50) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(self._jobs)
                .where(self._jobs.c.tenant_id == tenant_id)
                .order_by(self._jobs.c.created_at.desc())
                .limit(limit)
            ).mappings().all()
        return [self._row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_dict(row) -> dict:
        d = dict(row)
        if d.get("result_json"):
            try:
                d["result"] = json.loads(d["result_json"])
            except json.JSONDecodeError:
                d["result"] = None
        else:
            d["result"] = None
        d.pop("result_json", None)
        return d


job_store = JobStore()