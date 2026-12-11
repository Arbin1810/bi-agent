import json

from openai import OpenAI
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.llm.pricing import estimate_cost
from app.llm.usage import append_usage, monthly_cost
from app.tenancy.config import get_tenant_config
from app.tenancy.errors import (
    TenantBudgetExceeded,
    TenantIsolationError,
    TenantNotFoundError,
)
from app.utils.logger import logger
from config.settings import settings


class LLMClient:
    def __init__(self):
        kwargs = {"api_key": settings.openai_api_key}
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        self.client = OpenAI(**kwargs)
        self.model = settings.openai_model
        self.is_local = bool(settings.openai_base_url)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=2, max=10),
        # Tenancy errors are deterministic — retrying cannot fix them
        # and would delay the caller by the full backoff schedule.
        retry=retry_if_not_exception_type(
            (TenantBudgetExceeded, TenantIsolationError, TenantNotFoundError)
        ),
        reraise=True,
    )
    def complete(self, prompt: str, system: str = "", temperature: float = 0.1,
                 max_tokens: int = 4096, *, tenant_id: str | None = None) -> str:
        """
        tenant_id: optional. When set, applies the tenant's model /
        temperature / max_tokens overrides, enforces its monthly
        budget, and writes one usage line. When None, behavior is
        identical to pre-B4.
        """
        model = self.model
        if tenant_id is not None:
            cfg = get_tenant_config(tenant_id)
            if cfg.model:
                model = cfg.model
            if cfg.temperature is not None:
                temperature = cfg.temperature
            if cfg.max_tokens is not None:
                max_tokens = cfg.max_tokens

            if cfg.monthly_llm_budget_usd is not None:
                spent = monthly_cost(tenant_id)
                if spent >= cfg.monthly_llm_budget_usd:
                    raise TenantBudgetExceeded(
                        f"Tenant {tenant_id!r} has spent ${spent:.4f} of "
                        f"${cfg.monthly_llm_budget_usd:.2f} this month"
                    )

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        logger.debug(f"LLM call: {len(prompt)} chars (local={self.is_local}, model={model})")

        if self.is_local:
            resp = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={
                    "options": {
                        "num_ctx": 8192,
                        "num_predict": 4096,
                    }
                },
            )
        else:
            resp = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )

        if tenant_id is not None:
            usage = getattr(resp, "usage", None)
            pt = int(getattr(usage, "prompt_tokens", 0) or 0)
            ct = int(getattr(usage, "completion_tokens", 0) or 0)
            append_usage(
                tenant_id=tenant_id,
                model=model,
                prompt_tokens=pt,
                completion_tokens=ct,
                cost_usd_estimate=estimate_cost(model, pt, ct),
                kind="complete",
            )

        return resp.choices[0].message.content

    def complete_json(self, prompt: str, system: str = "", temperature: float = 0.1,
                      *, tenant_id: str | None = None) -> dict:
        raw = self.complete(prompt, system, temperature, tenant_id=tenant_id)
        parsed = self._try_parse(raw)
        if parsed is not None:
            return parsed

        logger.warning("First JSON parse failed, asking model to repair")
        repair_prompt = (
            "The following text was supposed to be valid JSON but is broken "
            "or truncated. Return ONLY a valid, complete JSON object. "
            "Do not include markdown fences or commentary.\n\n"
            f"BROKEN:\n{raw[:3000]}"
        )
        raw2 = self.complete(repair_prompt, temperature=0.0, max_tokens=4096,
                             tenant_id=tenant_id)
        parsed2 = self._try_parse(raw2)
        if parsed2 is not None:
            return parsed2

        logger.error(f"JSON repair failed. Original: {raw[:500]}")
        return {"error": "unparseable_json", "raw_excerpt": raw[:500]}

    @staticmethod
    def _try_parse(raw: str):
        if not raw:
            return None
        s = raw.strip()

        if s.startswith("```"):
            s = s.split("```", 2)
            if len(s) >= 2:
                s = s[1]
                s = s.removeprefix("json")
        s = s.strip()

        start = s.find("{")
        if start == -1:
            return None

        depth = 0
        in_string = False
        escape = False
        end = -1
        for i in range(start, len(s)):
            ch = s[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break

        if end == -1:
            return None

        candidate = s[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            import re
            candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                return None


llm = LLMClient()