"""Typed exceptions for tenancy. Never raise bare Exception for
isolation violations — callers may want to distinguish isolation
failures from other errors."""


class TenantError(Exception):
    """Base class for tenancy errors."""


class TenantNotFoundError(TenantError):
    """Tenant id is not registered."""


class TenantIsolationError(TenantError):
    """An operation tried to access data belonging to another tenant.

    Raised when:
      * a DataFrame passed to a tenant-scoped executor is not provenance-
        stamped for the current tenant, OR
      * code attempts to cross a tenant boundary via the contextvar.
    """