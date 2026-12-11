"""
Provision a new tenant (Phase B5).

Registers the tenant, creates its directory tree, and — if --from is
given — copies an existing transactions CSV into the tenant's data
dir. Idempotent: re-running against an existing tenant does not fail.

Usage:
    python scripts/provision_tenant.py acme
    python scripts/provision_tenant.py acme --display-name "ACME Corp"
    python scripts/provision_tenant.py acme --from data/transactions.csv
    python scripts/provision_tenant.py acme --from data/transactions.csv \
        --model gpt-4o-mini --budget-usd 25.0

Exit codes:
    0  tenant provisioned (or already existed, no changes needed)
    1  invalid args, source CSV missing, or registry error
"""

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.tenancy import registry  # noqa: E402
from app.tenancy.config import set_tenant_config  # noqa: E402
from app.tenancy.errors import TenantNotFoundError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Provision a tenant: register it, create dirs, optionally seed data.",
    )
    parser.add_argument("tenant_id", help="lowercase alnum, _ or -; 1-64 chars")
    parser.add_argument("--display-name", default=None,
                        help="human-friendly name (defaults to tenant_id)")
    parser.add_argument("--from", dest="source_csv", default=None,
                        help="path to a transactions.csv to seed this tenant's data dir")
    parser.add_argument("--model", default=None,
                        help="override settings.openai_model for this tenant")
    parser.add_argument("--temperature", type=float, default=None,
                        help="override default temperature for this tenant")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="override default max_tokens for this tenant")
    parser.add_argument("--budget-usd", type=float, default=None,
                        help="monthly LLM budget cap in USD (soft; 0 = blocked)")
    parser.add_argument("--retention-days", type=int, default=None,
                        help="report retention window (B5 wires the cleanup)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing seeded CSV at the tenant's data dir")
    args = parser.parse_args()

    # 1. Register + create dirs. Idempotent.
    try:
        existing = registry.get(args.tenant_id, raise_if_missing=False)
        if existing is None:
            registry.create(args.tenant_id,
                            display_name=args.display_name or args.tenant_id)
            print(f"[provision] registered tenant {args.tenant_id!r}")
        else:
            print(f"[provision] tenant {args.tenant_id!r} already registered "
                  f"(created {existing.get('created_at')})")
    except ValueError as e:
        print(f"[FAIL] invalid tenant_id: {e}")
        return 1

    # 2. Optional data seeding.
    target_csv = registry.transactions_csv(args.tenant_id)
    if args.source_csv:
        src = Path(args.source_csv)
        if not src.is_absolute():
            src = _PROJECT_ROOT / src
        if not src.exists():
            print(f"[FAIL] source CSV not found: {src}")
            return 1
        if target_csv.exists() and not args.force:
            print(f"[provision] tenant CSV already exists at {target_csv} "
                  f"(pass --force to overwrite)")
        else:
            target_csv.parent.mkdir(parents=True, exist_ok=True)
            target_csv.write_bytes(src.read_bytes())
            size_mb = target_csv.stat().st_size / 1e6
            print(f"[provision] seeded {target_csv} ({size_mb:.2f} MB) from {src}")

    # 3. Optional config. Only writes fields that were explicitly passed.
    overrides = {}
    if args.model is not None:
        overrides["model"] = args.model
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
    if args.max_tokens is not None:
        overrides["max_tokens"] = args.max_tokens
    if args.budget_usd is not None:
        overrides["monthly_llm_budget_usd"] = args.budget_usd
    if args.retention_days is not None:
        overrides["report_retention_days"] = args.retention_days
    if overrides:
        try:
            cfg = set_tenant_config(args.tenant_id, **overrides)
            print(f"[provision] config set: {cfg.model_dump(exclude_none=True)}")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] config rejected: {e}")
            return 1

    # 4. Summary.
    print()
    print(f"Tenant:     {args.tenant_id}")
    print(f"Data dir:   {registry.data_dir(args.tenant_id)}")
    print(f"Reports:    {registry.reports_dir(args.tenant_id)}")
    print(f"Charts:     {registry.charts_dir(args.tenant_id)}")
    print(f"CSV:        {target_csv} "
          f"({'present' if target_csv.exists() else 'NOT SEEDED'})")

    try:
        registry.get(args.tenant_id)
    except TenantNotFoundError:
        print("[FAIL] registry lost the tenant between create and summary")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())