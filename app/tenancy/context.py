"""
Request/task-scoped tenant context.

Uses a contextvar so no function signature has to grow a tenant_id
parameter. Every layer can call current_tenant_id() and get the right
answer without threading it through.

Contract:
  * Default value is DEFAULT_TENANT_ID, so code that never enters a
    tenant_scope() behaves exactly as before (single-tenant legacy path).
  * tenant_scope() is a context manager AND a decorator. It always
    resets on exit, including on exception, so a leaked contextvar
    cannot corrupt a subsequent run.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

DEFAULT_TENANT_ID = "default"

_current_tenant: ContextVar[str] = ContextVar(
    "current_tenant_id", default=DEFAULT_TENANT_ID
)


@dataclass(frozen=True)
class TenantContext:
    """
    Immutable snapshot of the current tenant's identity + config.

    Populated by tenant_scope() from the registry. Immutable so no
    downstream code accidentally mutates the tenant identity mid-run.
    """

    tenant_id: str
    display_name: str
    data_dir: str
    reports_dir: str
    charts_dir: str
    config: dict[str, Any] = field(default_factory=dict)


def current_tenant_id() -> str:
    """Return the tenant id for the current context (DEFAULT_TENANT_ID
    if no scope is active)."""
    return _current_tenant.get()


@contextmanager
def tenant_scope(tenant_id: str | None = None) -> Iterator[str]:
    """
    Enter a tenant scope. Always resets the contextvar on exit.

    Usage:
        with tenant_scope("acme"):
            workflow.run(...)          # sees tenant_id == "acme"
        # outside: back to the previous value (DEFAULT_TENANT_ID)

    Passing None means "use DEFAULT_TENANT_ID"; still resets cleanly.
    """
    tid = tenant_id or DEFAULT_TENANT_ID
    token = _current_tenant.set(tid)
    try:
        yield tid
    finally:
        _current_tenant.reset(token)