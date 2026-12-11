# Multi-tenancy

Phase B adds first-class multi-tenancy to the BI pipeline. Every
artifact the pipeline produces — data, reports, charts, LLM usage,
config — is scoped to a tenant. Tenant A never sees tenant B's rows,
reports, charts, or spend.

This document is the contract. If a future change violates anything
below, that change is a bug.

---

## 1. Tenant identity

A tenant is identified by a `tenant_id` string:

Valid: `acme`, `big-co`, `t_001`, `customer_42`
Invalid: `ACME` (uppercase), `a/b` (slash), `-acme` (leading hyphen),
`x` * 65 (too long)

`DEFAULT_TENANT_ID = "default"` is a **virtual** tenant that maps to
the legacy pre-B1 paths. See §4.

Tenants are persisted in `storage/tenants.db` (SQLite, SQLAlchemy
core — no ORM). `registry` in `app.tenancy.registry` is the single
source of truth.

---

## 2. The contextvar contract

The current tenant is stored in a `contextvars.ContextVar`:

```python
from app.tenancy import current_tenant_id, tenant_scope

current_tenant_id()         # "default" outside any scope
with tenant_scope("acme"):
    current_tenant_id()     # "acme"
# back to "default" — reset in finally, even on exception