"""Typed exceptions for tenancy."""


class TenantError(Exception):
    """Base class for tenancy errors."""


class TenantNotFoundError(TenantError):
    """Tenant id is not registered."""


class TenantIsolationError(TenantError):
    """An operation tried to access data belonging to another tenant."""


class TenantBudgetExceeded(TenantError):
    """
    A tenant's monthly LLM budget cap has been reached.

    Raised by LLMClient.complete() before the underlying API call is
    made, so no charge is incurred. Only raised when the tenant has a
    non-None monthly_llm_budget_usd in its config.
    """