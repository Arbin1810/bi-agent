"""
Provision a new tenant (Phase B5, extended in C2 with --issue-key).

Usage:
    python scripts/provision_tenant.py acme
    python scripts/provision_tenant.py acme --display-name "ACME Corp"
    python scripts/provision_tenant.py acme --from data/transactions.csv
    python scripts/provision_tenant.py acme --issue-key --key-label "prod"

Exit codes:
    0  success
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
        description="Provision a tenant: register it, create dirs, "
                    "optionally seed data, optionally issue an API key.",
    )
    parser.add_argument("tenant_id", help="lowercase alnum, _ or -; 1-64 chars")
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--from", dest="source_csv", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--retention-days", type=int, default=None)
    parser.add_argument("--force", action="store_true")

    # C2 additions
    parser.add_argument("--issue-key", action="store_true",
                        help="generate and print a new API key (shown once)")
    parser.add_argument("--key-label", default="",
                        help="label for the issued key (e.g. 'prod', 'ci')")
    parser.add_argument("--list-keys", action="store_true",
                        help="list existing key metadata for this tenant")

    args = parser.parse_args()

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

    # ---- API keys (C2) ------------------------------------------------
    if args.issue_key:
        issued = registry.issue_key(args.tenant_id, label=args.key_label)
        print()
        print("[provision] === API KEY (shown once — copy it now) ===")
        print(f"  key_id : {issued['key_id']}")
        print(f"  tenant : {issued['tenant_id']}")
        print(f"  label  : {issued['label'] or '(none)'}")
        print(f"  key    : {issued['plaintext']}")
        print()
        print("  Send it as: Authorization: Bearer <key>")
        print("  It cannot be recovered — store it in a secret manager.")

    if args.list_keys:
        keys = registry.list_keys(args.tenant_id, include_revoked=True)
        print()
        print(f"[provision] {len(keys)} key(s) for {args.tenant_id!r}:")
        for k in keys:
            state = f"revoked {k['revoked_at']}" if k["revoked_at"] else "active"
            print(f"  {k['key_id']}  {state}  label={k['label'] or '-'}  "
                  f"created={k['created_at']}")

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