"""
Tenant registry (Phase B1).

Persists tenant metadata in storage/tenants.db (SQLite via SQLAlchemy
2.0 core — no ORM dependency, no new pip package).

Layout after B1:
    storage/
      tenants.db                     # this registry
      tenants/
        <tenant_id>/
          data/
            transactions.csv
          reports/
          charts/
      reports/                       # legacy default-tenant dir, untouched
      charts/                        # legacy default-tenant dir, untouched

DEFAULT_TENANT_ID ("default") is a virtual tenant that maps to the
legacy paths, so existing tests + verify_scenarios.py keep working
without a migration. It is registered on first access but no
directory is created for it — it uses data/transactions.csv directly.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    select,
    insert,
    update,
)
from sqlalchemy.engine import Engine

from app.tenancy.context import DEFAULT_TENANT_ID
from app.tenancy.errors import TenantNotFoundError
from app.utils.logger import logger
from config.settings import settings

_VALID_TENANT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _validate_tenant_id(tenant_id: str) -> str:
    if not _VALID_TENANT_ID.match(tenant_id or ""):
        raise ValueError(
            f"Invalid tenant_id {tenant_id!r}. Must match "
            f"{_VALID_TENANT_ID.pattern} (lowercase alnum, _ or -, "
            f"1-64 chars, start alnum)."
        )
    return tenant_id


class TenantRegistry:
    """
    Registry of tenants. Thread-safe enough for the current
    single-process pipeline: SQLAlchemy connections are created per
    call, SQLite handles concurrent reads.
    """

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (Path(settings.storage_path) / "tenants.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(f"sqlite:///{self.db_path}")
        self._metadata = MetaData()
        self._tenants = Table(
            "tenants", self._metadata,
            Column("tenant_id", String(64), primary_key=True),
            Column("display_name", String(255), nullable=False),
            Column("created_at", String(32), nullable=False),
            Column("config_json", Text, nullable=False, default="{}"),
        )
        self._metadata.create_all(self.engine)
        self._ensure_default_tenant()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def create(
        self,
        tenant_id: str,
        display_name: str | None = None,
        config: dict[str, Any] | None = None,
        provision_dirs: bool = True,
    ) -> dict:
        """
        Register a new tenant. Idempotent — if the tenant already
        exists, returns it unchanged (does NOT overwrite display_name
        or config; use update_config() for that).
        """
        _validate_tenant_id(tenant_id)
        existing = self.get(tenant_id, raise_if_missing=False)
        if existing is not None:
            if provision_dirs:
                self._provision_dirs(tenant_id)
            return existing

        row = {
            "tenant_id": tenant_id,
            "display_name": display_name or tenant_id,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "config_json": json.dumps(config or {}),
        }
        with self.engine.begin() as conn:
            conn.execute(insert(self._tenants).values(**row))
        if provision_dirs:
            self._provision_dirs(tenant_id)
        logger.info(f"[tenancy] created tenant {tenant_id!r}")
        return self._row_to_dict(row)

    def update_config(self, tenant_id: str, config: dict[str, Any]) -> dict:
        _validate_tenant_id(tenant_id)
        with self.engine.begin() as conn:
            conn.execute(
                update(self._tenants)
                .where(self._tenants.c.tenant_id == tenant_id)
                .values(config_json=json.dumps(config))
            )
        return self.get(tenant_id)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def get(self, tenant_id: str, raise_if_missing: bool = True) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self._tenants).where(self._tenants.c.tenant_id == tenant_id)
            ).mappings().first()
        if row is None:
            if raise_if_missing:
                raise TenantNotFoundError(f"Tenant {tenant_id!r} not registered")
            return None
        return self._row_to_dict(row)

    def list(self) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(self._tenants).order_by(self._tenants.c.tenant_id)).mappings().all()
        return [self._row_to_dict(r) for r in rows]

    def exists(self, tenant_id: str) -> bool:
        return self.get(tenant_id, raise_if_missing=False) is not None

    # ------------------------------------------------------------------
    # Paths (delegated to settings for the default-tenant exception)
    # ------------------------------------------------------------------
    def data_dir(self, tenant_id: str) -> Path:
        if tenant_id == DEFAULT_TENANT_ID:
            # Legacy path, no directory to create — points at data/
            return Path(settings.storage_path).parent / "data"
        return Path(settings.tenants_dir) / tenant_id / "data"

    def reports_dir(self, tenant_id: str) -> Path:
        if tenant_id == DEFAULT_TENANT_ID:
            return settings.reports_dir  # untouched legacy
        p = Path(settings.tenants_dir) / tenant_id / "reports"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def charts_dir(self, tenant_id: str) -> Path:
        if tenant_id == DEFAULT_TENANT_ID:
            return settings.charts_dir
        p = Path(settings.tenants_dir) / tenant_id / "charts"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def transactions_csv(self, tenant_id: str) -> Path:
        return self.data_dir(tenant_id) / "transactions.csv"

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _ensure_default_tenant(self) -> None:
        if not self.exists(DEFAULT_TENANT_ID):
            self.create(DEFAULT_TENANT_ID, display_name="Default tenant", provision_dirs=False)

    def _provision_dirs(self, tenant_id: str) -> None:
        base = Path(settings.tenants_dir) / tenant_id
        for sub in ("data", "reports", "charts"):
            (base / sub).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _row_to_dict(row) -> dict:
        d = dict(row)
        try:
            d["config"] = json.loads(d.pop("config_json", "{}") or "{}")
        except json.JSONDecodeError:
            d["config"] = {}
        return d


registry = TenantRegistry()