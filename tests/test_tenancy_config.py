"""
Phase B4 — per-tenant config, budget, and usage tests.

Proves:
  * defaults match current behavior (nothing changes for the default tenant)
  * config round-trips and is isolated per tenant
  * llm.complete(tenant_id=None) writes no usage line (backward compat)
  * llm.complete(tenant_id="acme") writes exactly one usage line to acme's file
  * estimate_cost is 0 for local/unknown models, positive for priced ones
  * budget: under → proceeds, at/over → TenantBudgetExceeded before the
    OpenAI client is called
  * model override reaches the outgoing request
  * complete_json forwards tenant_id
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


# ----------------------------------------------------------------------
# Config defaults + round-trip
# ----------------------------------------------------------------------
def test_default_config_is_empty(temp_storage):
    from app.tenancy.config import get_tenant_config
    cfg = get_tenant_config("default")
    assert cfg.model is None
    assert cfg.temperature is None
    assert cfg.max_tokens is None
    assert cfg.enabled_scenarios is None
    assert cfg.monthly_llm_budget_usd is None
    assert cfg.report_retention_days is None


def test_config_round_trip_and_isolation(temp_storage):
    from app.tenancy.config import get_tenant_config, set_tenant_config

    reg = temp_storage["registry"]
    reg.create("acme")
    reg.create("beta")

    set_tenant_config("acme", model="gpt-4o-mini", temperature=0.2,
                      monthly_llm_budget_usd=5.0)
    acme = get_tenant_config("acme")
    beta = get_tenant_config("beta")

    assert acme.model == "gpt-4o-mini"
    assert acme.temperature == 0.2
    assert acme.monthly_llm_budget_usd == 5.0
    assert beta.model is None
    assert beta.monthly_llm_budget_usd is None


def test_config_rejects_unknown_scenarios(temp_storage):
    from app.tenancy.config import set_tenant_config
    temp_storage["registry"].create("acme")
    with pytest.raises(Exception):
        set_tenant_config("acme", enabled_scenarios=["A1", "Z9"])


# ----------------------------------------------------------------------
# Pricing
# ----------------------------------------------------------------------
def test_estimate_cost_local_models_are_free():
    from app.llm.pricing import estimate_cost
    assert estimate_cost("llama3.1", 1000, 1000) == 0.0
    assert estimate_cost("qwen2.5:7b", 9999, 9999) == 0.0


def test_estimate_cost_unknown_model_is_zero():
    from app.llm.pricing import estimate_cost
    assert estimate_cost("some-model-nobody-heard-of", 5000, 5000) == 0.0


def test_estimate_cost_priced_model_is_positive():
    from app.llm.pricing import estimate_cost
    c = estimate_cost("gpt-4o-mini", 1000, 1000)
    assert c > 0.0


# ----------------------------------------------------------------------
# Usage: tenant_id=None writes nothing
# ----------------------------------------------------------------------
def _fake_response(prompt_tokens=10, completion_tokens=5, content="ok"):
    usage = SimpleNamespace(prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
    )


def test_no_usage_written_when_tenant_id_is_none(temp_storage, monkeypatch):
    from app.llm import client as client_mod
    from app.tenancy.registry import registry as real_registry

    reg = temp_storage["registry"]
    reg.create("acme")

    monkeypatch.setattr(
        client_mod.llm.client.chat.completions, "create",
        lambda **kw: _fake_response(),
    )

    client_mod.llm.complete("hello")  # no tenant_id

    assert not reg.usage_log("acme").exists()


# ----------------------------------------------------------------------
# Usage: tenant_id set → one line, correct tenant
# ----------------------------------------------------------------------
def test_usage_written_under_correct_tenant(temp_storage, monkeypatch):
    from app.llm import client as client_mod

    reg = temp_storage["registry"]
    reg.create("acme")
    reg.create("beta")

    monkeypatch.setattr(
        client_mod.llm.client.chat.completions, "create",
        lambda **kw: _fake_response(),
    )

    client_mod.llm.complete("hello", tenant_id="acme")
    client_mod.llm.complete("hello", tenant_id="beta")

    acme_lines = reg.usage_log("acme").read_text().splitlines()
    beta_lines = reg.usage_log("beta").read_text().splitlines()
    assert len(acme_lines) == 1
    assert len(beta_lines) == 1
    assert '"tenant_id": "acme"' in acme_lines[0]
    assert '"tenant_id": "beta"' in beta_lines[0]


# ----------------------------------------------------------------------
# Budget enforcement
# ----------------------------------------------------------------------
def test_budget_under_limit_proceeds(temp_storage, monkeypatch):
    from app.llm import client as client_mod
    from app.tenancy.config import set_tenant_config

    reg = temp_storage["registry"]
    reg.create("acme")
    set_tenant_config("acme", monthly_llm_budget_usd=100.0)

    called = {"n": 0}
    def fake_create(**kw):
        called["n"] += 1
        return _fake_response()
    monkeypatch.setattr(client_mod.llm.client.chat.completions, "create", fake_create)

    client_mod.llm.complete("hi", tenant_id="acme")
    assert called["n"] == 1


def test_budget_at_limit_raises_before_client_call(temp_storage, monkeypatch):
    from app.llm import client as client_mod
    from app.tenancy.config import set_tenant_config
    from app.tenancy.errors import TenantBudgetExceeded

    reg = temp_storage["registry"]
    reg.create("acme")
    set_tenant_config("acme", monthly_llm_budget_usd=0.0)

    called = {"n": 0}
    def fake_create(**kw):
        called["n"] += 1
        return _fake_response()
    monkeypatch.setattr(client_mod.llm.client.chat.completions, "create", fake_create)

    with pytest.raises(TenantBudgetExceeded):
        client_mod.llm.complete("hi", tenant_id="acme")
    assert called["n"] == 0, "client was called despite budget exceeded"


# ----------------------------------------------------------------------
# Model override reaches the outgoing request
# ----------------------------------------------------------------------
def test_model_override_reaches_request(temp_storage, monkeypatch):
    from app.llm import client as client_mod
    from app.tenancy.config import set_tenant_config

    reg = temp_storage["registry"]
    reg.create("acme")
    set_tenant_config("acme", model="gpt-4o-mini")

    seen = {}
    def fake_create(**kw):
        seen.update(kw)
        return _fake_response()
    monkeypatch.setattr(client_mod.llm.client.chat.completions, "create", fake_create)

    client_mod.llm.complete("hi", tenant_id="acme")
    assert seen["model"] == "gpt-4o-mini"


# ----------------------------------------------------------------------
# complete_json forwards tenant_id
# ----------------------------------------------------------------------
def test_complete_json_forwards_tenant_id(temp_storage, monkeypatch):
    from app.llm import client as client_mod

    reg = temp_storage["registry"]
    reg.create("acme")

    monkeypatch.setattr(
        client_mod.llm.client.chat.completions, "create",
        lambda **kw: _fake_response(content='{"a": 1}'),
    )

    out = client_mod.llm.complete_json("prompt", tenant_id="acme")
    assert out == {"a": 1}
    assert reg.usage_log("acme").exists()
    assert len(reg.usage_log("acme").read_text().splitlines()) == 1