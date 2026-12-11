"""
Per-tenant configuration (Phase B4).

Reads/writes the `config` JSON column on the tenant row. Every field
is optional; a missing field means "fall back to settings / caller
default", which is exactly the pre-B4 behavior. No existing caller
needs to know this module exists.

Public API:
    get_tenant_config(tenant_id) -> TenantConfig
    set_tenant_config(tenant_id, **overrides) -> TenantConfig

Semantics:
    get_tenant_config  — READ path. Never raises on corrupt stored
                         data; falls back to all-defaults so a single
                         bad row cannot break a pipeline run.
    set_tenant_config  — WRITE path. Validates BEFORE persisting. An
                         invalid override raises pydantic.ValidationError
                         and leaves the stored config unchanged.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from app.tenancy.registry import registry

KNOWN_SCENARIO_IDS = {"A1", "A2", "A3", "A4"}


class TenantConfig(BaseModel):
    """
    All fields default to None, meaning "inherit". A tenant with an
    empty config behaves identically to the pre-B4 pipeline.

    model                   override settings.openai_model for this tenant
    temperature             override caller's temperature
    max_tokens              override caller's max_tokens
    enabled_scenarios       subset of {A1,A2,A3,A4}; None = all four
    monthly_llm_budget_usd  soft cap; None = uncapped
    report_retention_days   B5 wires the cleanup; None = keep forever
    """

    model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    enabled_scenarios: list[str] | None = None
    monthly_llm_budget_usd: float | None = Field(default=None, ge=0.0)
    report_retention_days: int | None = Field(default=None, ge=1)

    @field_validator("enabled_scenarios")
    @classmethod
    def _validate_scenarios(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        unknown = set(v) - KNOWN_SCENARIO_IDS
        if unknown:
            raise ValueError(
                f"unknown scenario ids {sorted(unknown)}; "
                f"must be a subset of {sorted(KNOWN_SCENARIO_IDS)}"
            )
        return v


def get_tenant_config(tenant_id: str) -> TenantConfig:
    """
    Return the tenant's config with defaults applied for any missing
    keys. Never raises on a malformed config — invalid stored data
    yields an empty TenantConfig (all defaults) so a single bad row
    cannot break a run.
    """
    row = registry.get(tenant_id, raise_if_missing=False)
    raw = (row or {}).get("config") or {}
    try:
        return TenantConfig(**raw)
    except Exception:  # noqa: BLE001 — config must never break a run
        return TenantConfig()


def set_tenant_config(tenant_id: str, **overrides) -> TenantConfig:
    """
    Merge `overrides` into the tenant's stored config and return the
    resulting TenantConfig. Only the keys passed are changed; other
    stored keys are preserved. Passing None explicitly clears a field.

    The merged config is validated BEFORE persisting. An invalid
    override raises pydantic.ValidationError and leaves the stored
    config unchanged — silent coercion to defaults is never allowed
    on the write path.
    """
    row = registry.get(tenant_id)
    current = dict(row.get("config") or {})
    current.update(overrides)
    validated = TenantConfig(**current)  # raises on invalid
    registry.update_config(tenant_id, validated.model_dump(exclude_none=False))
    return validated