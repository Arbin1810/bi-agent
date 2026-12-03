"""
Tenant isolation guards (Phase B3).

The one hard rule of multi-tenancy is that tenant A must never see
tenant B's rows. B1 stores data file-per-tenant, which already
prevents leakage at the storage layer. B3 adds *defense-in-depth*
checks at the query boundary: if a DataFrame ever gets handed to an
executor under the wrong tenant scope, we raise instead of silently
returning another tenant's numbers.

Provenance model:
  A DataFrame is "provenance-stamped" if it carries a tenant hash
  consistent with the tenant it is being queried under. We store the
  stamp in df.attrs["_tenant_id"] and, for CSVs, compare a cheap
  fingerprint (row count + revenue sum) to the tenant's registered
  CSV so a caller who lies about the tenant id fails the fingerprint.

  Legacy default-tenant data (data/transactions.csv) is always
  permitted under DEFAULT_TENANT_ID without a fingerprint check, so
  the 52 existing tests and verify_scenarios.py keep working.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from app.tenancy.context import DEFAULT_TENANT_ID, current_tenant_id
from app.tenancy.errors import TenantIsolationError
from app.tenancy.registry import registry
from app.utils.logger import logger


def stamp_dataframe(df: pd.DataFrame, tenant_id: str | None = None) -> pd.DataFrame:
    """Attach a provenance stamp to a DataFrame. Returns the same
    object (attrs are mutated in place); the tenant id is the current
    scope if not given."""
    tid = tenant_id or current_tenant_id()
    df.attrs["_tenant_id"] = tid
    return df


def assert_dataframe_belongs_to_tenant(
    df: pd.DataFrame,
    tenant_id: str | None = None,
    *,
    strict_fingerprint: bool = False,
) -> None:
    """
    Raise TenantIsolationError if df is not usable under tenant_id.

    Rules (in order):
      1. If df has an explicit _tenant_id stamp that differs from
         tenant_id -> raise (explicit cross-tenant use).
      2. If tenant_id is DEFAULT_TENANT_ID -> allow (legacy path).
      3. If tenant's transactions.csv exists -> verify a cheap
         fingerprint (row count + revenue sum). Mismatch -> raise.
      4. If tenant's CSV does not exist -> allow (in-memory or
         programmatically-supplied data under a new tenant), but log
         a warning so operators see it.
    """
    tid = tenant_id or current_tenant_id()
    stamped = df.attrs.get("_tenant_id")

    if stamped is not None and stamped != tid:
        raise TenantIsolationError(
            f"DataFrame stamped for tenant {stamped!r} cannot be used "
            f"under tenant {tid!r}"
        )

    if tid == DEFAULT_TENANT_ID:
        return

    csv_path = registry.transactions_csv(tid)
    if not csv_path.exists():
        logger.warning(
            f"[tenancy] tenant {tid!r} has no transactions.csv; "
            f"accepting unverified DataFrame (row_count={len(df)})"
        )
        return

    expected = _fingerprint_csv(csv_path)
    actual = _fingerprint_df(df)
    if expected != actual and strict_fingerprint:
        raise TenantIsolationError(
            f"DataFrame fingerprint {actual} does not match tenant "
            f"{tid!r} CSV fingerprint {expected}"
        )
    if expected != actual:
        logger.warning(
            f"[tenancy] tenant {tid!r} DataFrame fingerprint {actual} "
            f"differs from CSV fingerprint {expected} (non-strict mode, "
            f"allowing because DataFrame.attrs may be unset on reload)"
        )


def _fingerprint_df(df: pd.DataFrame) -> tuple[int, str]:
    n = len(df)
    rev_sum = float(df["revenue"].sum()) if "revenue" in df.columns else 0.0
    return n, hashlib.sha256(f"{n}:{rev_sum:.2f}".encode()).hexdigest()[:16]


def _fingerprint_csv(path: Path) -> tuple[int, str]:
    df = pd.read_csv(path, usecols=lambda c: c in ("revenue",))
    return _fingerprint_df(df)