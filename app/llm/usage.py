"""
Per-tenant LLM usage logging (Phase B4).

One JSON object per line, appended to the tenant's usage.jsonl. Called
by LLMClient.complete() only when tenant_id is provided; the default
(tenant_id=None) path writes nothing, so pre-B4 callers produce no I/O.

Also exposes monthly_cost(tenant_id) used by the budget check.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from app.tenancy.registry import registry
from app.utils.logger import logger


def append_usage(
    *,
    tenant_id: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd_estimate: float,
    kind: str,
) -> None:
    """Append one usage line. Failures never break the pipeline."""
    record = {
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "tenant_id": tenant_id,
        "model": model,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "cost_usd_estimate": round(float(cost_usd_estimate), 8),
        "kind": kind,
    }
    try:
        path = registry.usage_log(tenant_id)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception as exc:  # noqa: BLE001 — usage logging must not fail a run
        logger.warning(f"[usage] failed to append usage line for {tenant_id!r}: {exc}")


def monthly_cost(tenant_id: str, *, now: datetime | None = None) -> float:
    """
    Sum cost_usd_estimate for the current calendar month. Returns 0.0
    if the tenant has no usage file or the file is unreadable.
    """
    path = registry.usage_log(tenant_id)
    if not path.exists():
        return 0.0

    ref = now or datetime.now(UTC)
    prefix = ref.strftime("%Y-%m")  # matches ISO timestamp prefix

    total = 0.0
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or not line.startswith('{"ts":"' + prefix):
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                total += float(rec.get("cost_usd_estimate") or 0.0)
    except OSError as exc:
        logger.warning(f"[usage] failed to read usage for {tenant_id!r}: {exc}")
        return 0.0
    return round(total, 8)