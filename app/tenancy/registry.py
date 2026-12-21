"""
Tenant registry (Phase B1, extended in B4 for config, C2 for API keys).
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
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

from app.tenancy.api_keys import generate_key, hash_key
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
        self._api_keys = Table(
            "api_keys", self._metadata,
            Column("key_id", String(32), primary_key=True),
            Column("tenant_id", String(64), nullable=False),
            Column("key_hash", String(64), nullable=False, unique=True),
            Column("label", String(128), nullable=False, default=""),
            Column("created_at", String(32), nullable=False),
            Column("revoked_at", String(32), nullable=True),
        )
        self._metadata.create_all(self.engine)
        self._ensure_default_tenant()

    # ------------------------------------------------------------------
    # Tenant write
    # ------------------------------------------------------------------
    def create(
        self,
        tenant_id: str,
        display_name: str | None = None,
        config: dict[str, Any] | None = None,
        provision_dirs: bool = True,
    ) -> dict:
        _validate_tenant_id(tenant_id)
        existing = self.get(tenant_id, raise_if_missing=False)
        if existing is not None:
            if provision_dirs:
                self._provision_dirs(tenant_id)
            return existing

        row = {
            "tenant_id": tenant_id,
            "display_name": display_name or tenant_id,
            "created_at": datetime.now(UTC).isoformat(timespec="microseconds"),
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
    # Tenant read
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
            rows = conn.execute(
                select(self._tenants).order_by(self._tenants.c.tenant_id)
            ).mappings().all()
        return [self._row_to_dict(r) for r in rows]

    def exists(self, tenant_id: str) -> bool:
        return self.get(tenant_id, raise_if_missing=False) is not None

    # ------------------------------------------------------------------
    # API keys (Phase C2)
    # ------------------------------------------------------------------
    def issue_key(self, tenant_id: str, label: str = "") -> dict:
        """
        Generate and store a new API key for tenant_id. Returns:
            {"key_id", "tenant_id", "label", "created_at", "plaintext"}
        `plaintext` is present ONLY in this return value — the caller
        must deliver it to the user; it is never recoverable after.
        """
        self.get(tenant_id)  # raise TenantNotFoundError if missing
        plaintext, key_hash = generate_key()
        key_id = plaintext[-8:]  # last 8 chars of plaintext; unique enough for display
        row = {
            "key_id": key_id,
            "tenant_id": tenant_id,
            "key_hash": key_hash,
            "label": label,
            "created_at": datetime.now(UTC).isoformat(timespec="microseconds"),
            "revoked_at": None,
        }
        with self.engine.begin() as conn:
            conn.execute(insert(self._api_keys).values(**row))
        logger.info(f"[api_keys] issued key {key_id} for tenant {tenant_id!r}")
        return {**row, "plaintext": plaintext}

    def resolve_key(self, plaintext: str) -> str | None:
        """
        Return the tenant_id for a valid, non-revoked key, else None.
        Never raises. Uses hash lookup — the plaintext key never
        reaches the DB.
        """
        if not plaintext:
            return None
        digest = hash_key(plaintext)
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self._api_keys)
                .where(self._api_keys.c.key_hash == digest)
            ).mappings().first()
        if row is None or row.get("revoked_at") is not None:
            return None
        return row["tenant_id"]

    def revoke_key(self, key_id: str) -> bool:
        """Mark a key revoked. Returns True if a live key was revoked."""
        now = datetime.now(UTC).isoformat(timespec="microseconds")
        with self.engine.begin() as conn:
            result = conn.execute(
                update(self._api_keys)
                .where(self._api_keys.c.key_id == key_id)
                .where(self._api_keys.c.revoked_at.is_(None))
                .values(revoked_at=now)
            )
        revoked = result.rowcount > 0
        if revoked:
            logger.info(f"[api_keys] revoked key {key_id}")
        return revoked

    def list_keys(self, tenant_id: str, include_revoked: bool = False) -> list[dict]:
        """List key metadata for a tenant. Never includes the hash."""
        stmt = select(self._api_keys).where(self._api_keys.c.tenant_id == tenant_id)
        if not include_revoked:
            stmt = stmt.where(self._api_keys.c.revoked_at.is_(None))
        stmt = stmt.order_by(self._api_keys.c.created_at.desc())
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [
            {
                "key_id": r["key_id"],
                "tenant_id": r["tenant_id"],
                "label": r["label"],
                "created_at": r["created_at"],
                "revoked_at": r["revoked_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    def data_dir(self, tenant_id: str) -> Path:
        if tenant_id == DEFAULT_TENANT_ID:
            return Path(settings.storage_path).parent / "data"
        return Path(settings.tenants_dir) / tenant_id / "data"

    def reports_dir(self, tenant_id: str) -> Path:
        if tenant_id == DEFAULT_TENANT_ID:
            return settings.reports_dir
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

    def usage_log(self, tenant_id: str) -> Path:
        base = Path(settings.tenants_dir) / tenant_id
        if tenant_id == DEFAULT_TENANT_ID:
            base = Path(settings.storage_path) / "_default_usage_parent"
        base.mkdir(parents=True, exist_ok=True)
        return base / "usage.jsonl"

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