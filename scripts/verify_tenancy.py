"""
Phase B3 + B4 verifier — proves tenant isolation AND per-tenant
config/budget/usage end-to-end.

B3 checks (5):
  * per-tenant headline totals are distinct and correct
  * cross-tenant DataFrame is rejected
  * contextvar resets after scope

B4 checks (3):
  * per-tenant config is isolated (acme.model != beta.model)
  * LLM usage lines land under the right tenant
  * budget exceeded raises before the underlying client is called

Exits 0 on success, 1 on failure. Idempotent — resets tenant config
and usage logs at the top of every run so a stale or corrupted
tenants.db from an earlier run cannot break a rerun.

Run from project root:
    python scripts/verify_tenancy.py
"""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.data.connectors import DataFrameSQLExecutor  # noqa: E402
from app.tenancy import (  # noqa: E402
    TenantIsolationError,
    current_tenant_id,
    registry,
    tenant_scope,
)
from app.tenancy.isolation import (  # noqa: E402
    assert_dataframe_belongs_to_tenant,
    stamp_dataframe,
)

ROOT = _PROJECT_ROOT
SOURCE_CSV = ROOT / "data" / "transactions.csv"

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"[{status}] {name}{suffix}")
    if not ok:
        failures.append(name)


def _fake_response(prompt_tokens=10, completion_tokens=5, content="ok"):
    usage = SimpleNamespace(prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
    )


def main() -> int:
    if not SOURCE_CSV.exists():
        print(f"[FAIL] source CSV missing: {SOURCE_CSV}")
        print("       run scripts/generate_dataset.py first")
        return 1

    print(f"Source dataset sha256: {hashlib.sha256(SOURCE_CSV.read_bytes()).hexdigest()}")
    print()

    base_df = pd.read_csv(SOURCE_CSV, parse_dates=["date"])

    # ------------------------------------------------------------------
    # Provision tenants (idempotent) + reset config/usage so this script
    # is safe to rerun against a tenants.db polluted by a prior run.
    # ------------------------------------------------------------------
    for tid in ("acme", "beta"):
        registry.create(tid, display_name=tid.upper())
        # Reset config: a bad row written before B4's validation fix
        # would otherwise poison set_tenant_config() below.
        registry.update_config(tid, {})
    print(f"Tenants: {[t['tenant_id'] for t in registry.list()]}")
    print()

    # Reset usage logs so per-tenant counts are deterministic across runs.
    for tid in ("acme", "beta"):
        p = registry.usage_log(tid)
        if p.exists():
            p.unlink()

    # ------------------------------------------------------------------
    # Write distinct per-tenant CSVs
    # ------------------------------------------------------------------
    acme_df = base_df.copy()
    acme_csv = registry.transactions_csv("acme")
    acme_df.to_csv(acme_csv, index=False)

    beta_df = base_df.copy()
    beta_df["revenue"] = beta_df["revenue"] * 2.0
    beta_csv = registry.transactions_csv("beta")
    beta_df.to_csv(beta_csv, index=False)
    print()

    # ==================================================================
    # B3 checks — isolation
    # ==================================================================
    sql = "SELECT SUM(revenue) AS total FROM transactions"

    with tenant_scope("acme"):
        acme_loaded = pd.read_csv(acme_csv, parse_dates=["date"])
        stamp_dataframe(acme_loaded, "acme")
        assert_dataframe_belongs_to_tenant(acme_loaded, strict_fingerprint=True)
        acme_total = float(DataFrameSQLExecutor(acme_loaded).execute(sql).iloc[0]["total"])

    with tenant_scope("beta"):
        beta_loaded = pd.read_csv(beta_csv, parse_dates=["date"])
        stamp_dataframe(beta_loaded, "beta")
        assert_dataframe_belongs_to_tenant(beta_loaded, strict_fingerprint=True)
        beta_total = float(DataFrameSQLExecutor(beta_loaded).execute(sql).iloc[0]["total"])

    default_total = float(DataFrameSQLExecutor(base_df).execute(sql).iloc[0]["total"])

    check("acme total equals default (unchanged multiplier)",
          abs(acme_total - default_total) < 0.01,
          f"{acme_total:,.2f} vs {default_total:,.2f}")
    check("beta total equals 2x default (2x multiplier)",
          abs(beta_total - 2 * default_total) < 0.01,
          f"{beta_total:,.2f} vs {2 * default_total:,.2f}")
    check("acme and beta totals differ",
          abs(acme_total - beta_total) > 1.0,
          f"|acme-beta|={abs(acme_total - beta_total):,.2f}")

    try:
        with tenant_scope("beta"):
            assert_dataframe_belongs_to_tenant(acme_loaded, strict_fingerprint=True)
        check("cross-tenant DataFrame rejected", False, "no TenantIsolationError")
    except TenantIsolationError as e:
        check("cross-tenant DataFrame rejected", True, str(e)[:60] + "...")

    check("contextvar reset after scope",
          current_tenant_id() == "default",
          f"got {current_tenant_id()!r}")

    # ==================================================================
    # B4 checks — config, usage, budget
    # ==================================================================
    from app.llm import client as client_mod
    from app.tenancy.config import get_tenant_config, set_tenant_config
    from app.tenancy.errors import TenantBudgetExceeded

    set_tenant_config("acme", model="gpt-4o-mini", monthly_llm_budget_usd=None)
    set_tenant_config("beta",  model="llama3.1",    monthly_llm_budget_usd=None)

    acme_cfg = get_tenant_config("acme")
    beta_cfg = get_tenant_config("beta")
    check("tenant config is isolated",
          acme_cfg.model == "gpt-4o-mini" and beta_cfg.model == "llama3.1",
          f"acme={acme_cfg.model} beta={beta_cfg.model}")

    # Swap the outgoing call for a fake — no network, no real LLM.
    original_create = client_mod.llm.client.chat.completions.create
    client_mod.llm.client.chat.completions.create = lambda **kw: _fake_response()
    try:
        client_mod.llm.complete("hi", tenant_id="acme")
        client_mod.llm.complete("hi", tenant_id="acme")
    finally:
        client_mod.llm.client.chat.completions.create = original_create

    acme_lines = (
        registry.usage_log("acme").read_text().splitlines()
        if registry.usage_log("acme").exists() else []
    )
    beta_lines = (
        registry.usage_log("beta").read_text().splitlines()
        if registry.usage_log("beta").exists() else []
    )
    check("usage lines land under the right tenant",
          len(acme_lines) == 2 and len(beta_lines) == 0,
          f"acme={len(acme_lines)} beta={len(beta_lines)}")

    # Budget: cap acme at 0, ensure the client is not invoked.
    set_tenant_config("acme", monthly_llm_budget_usd=0.0)

    called = {"n": 0}
    def fake_create(**kw):
        called["n"] += 1
        return _fake_response()
    client_mod.llm.client.chat.completions.create = fake_create
    try:
        try:
            client_mod.llm.complete("hi", tenant_id="acme")
            budget_raised = False
        except TenantBudgetExceeded:
            budget_raised = True
    finally:
        client_mod.llm.client.chat.completions.create = original_create

    check("budget exceeded raises before LLM call",
          budget_raised and called["n"] == 0,
          f"raised={budget_raised} client_calls={called['n']}")

    # Reset so the script remains idempotent for the next run.
    set_tenant_config("acme", monthly_llm_budget_usd=None)

    # ==================================================================
    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL TENANCY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())