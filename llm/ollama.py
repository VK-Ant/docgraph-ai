"""Provider-neutral, instrumented LLM adapter for Ollama, vLLM and SGLang."""
import json
import os
import re
import time
import requests
from contextvars import ContextVar
from config import LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT, LLM_API_KEY, LLM_API_URL
from observability.metrics import record_request
from observability.telemetry import span, record_otel_request

_SESSION = ContextVar("llm_provider_config", default={})


def configure_provider(provider=None, base_url=None, model=None, timeout=None, api_key=None):
    values = {"provider": provider or LLM_PROVIDER, "base_url": (base_url or LLM_BASE_URL).rstrip("/"),
              "model": model or LLM_MODEL, "timeout": timeout or LLM_TIMEOUT,
              "api_key": LLM_API_KEY if api_key is None else api_key}
    _SESSION.set(values)
    return values


def current_config():
    return {"provider": LLM_PROVIDER, "base_url": LLM_BASE_URL, "model": LLM_MODEL,
            "timeout": LLM_TIMEOUT, "api_key": LLM_API_KEY, **_SESSION.get()}


def _direct_generate(prompt, system="", model=None, temperature=0.0, include_metadata=False):
    cfg = current_config()
    provider, model = cfg["provider"], model or cfg["model"]
    base, timeout = cfg["base_url"].rstrip("/"), cfg["timeout"]
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    if provider == "ollama":
        payload = {"model": model, "system": system, "prompt": prompt, "stream": False,
                   "options": {"temperature": temperature}}
        response = requests.post(f"{base}/api/generate", json=payload, headers=headers, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        meta = {
            "total_duration_ms": (data.get("total_duration") or 0) / 1_000_000,
            "load_duration_ms": (data.get("load_duration") or 0) / 1_000_000,
            "prompt_eval_duration_ms": (data.get("prompt_eval_duration") or 0) / 1_000_000,
            "eval_duration_ms": (data.get("eval_duration") or 0) / 1_000_000,
            "done_reason": data.get("done_reason"),
        }
        result = (data.get("response", ""), data.get("prompt_eval_count"), data.get("eval_count"))
        return result + (meta,) if include_metadata else result
    if provider not in {"vllm", "sglang"}:
        raise ValueError(f"Unsupported LLM provider: {provider}. Choose ollama, vllm, or sglang.")
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    api_root = base if base.endswith("/v1") else base + "/v1"
    response = requests.post(f"{api_root}/chat/completions",
        json={"model": model, "messages": messages, "temperature": temperature, "stream": False},
        headers=headers, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    usage = data.get("usage") or {}
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    meta = {"provider_reported_total_tokens": usage.get("total_tokens")}
    result = (content, usage.get("prompt_tokens"), usage.get("completion_tokens"))
    return result + (meta,) if include_metadata else result


def ask_direct(prompt, system="", model=None, temperature=0.0, source="llm_adapter"):
    cfg = current_config()
    model, provider = model or cfg["model"], cfg["provider"]
    started = time.perf_counter()
    success, in_tokens, out_tokens, metadata, error = False, None, None, {}, None
    try:
        with span("llm.generate", {"llm.provider": provider, "llm.model": model,
                                   "llm.operation.name": "chat", "docgraph.source": source}) as current:
            content, in_tokens, out_tokens, metadata = _direct_generate(
                prompt, system, model, temperature, include_metadata=True)
            success = True
            if current is not None:
                current.set_attribute("llm.usage.input_tokens", int(in_tokens or 0))
                current.set_attribute("llm.usage.output_tokens", int(out_tokens or 0))
                for key, value in metadata.items():
                    if value is not None:
                        current.set_attribute("llm.response." + key, value)
            return content
    except Exception as exc:
        error = exc
        raise
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        known = in_tokens is not None and out_tokens is not None
        metadata = dict(metadata or {})
        metadata["request_wall_time_ms"] = round(elapsed, 3)
        record_request(provider, model, elapsed, success, in_tokens or 0, out_tokens or 0,
                       error, tokens_known=known, source=source, metadata=metadata)
        record_otel_request(provider, model, elapsed, success, in_tokens, out_tokens)


def gateway_headers():
    token = os.getenv("GATEWAY_API_TOKEN", "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def ask(prompt, system="", model=None, temperature=0.0, source="llm_adapter"):
    if LLM_API_URL:
        cfg = current_config()
        response = requests.post(f"{LLM_API_URL}/api/llm/generate",
            json={"prompt": prompt, "system": system, "model": model or cfg["model"],
                  "temperature": temperature, "provider": cfg["provider"], "base_url": cfg["base_url"],
                  "source": source},
            headers=gateway_headers(), timeout=LLM_TIMEOUT + 10)
        response.raise_for_status()
        return response.json()["response"]
    return ask_direct(prompt, system, model, temperature, source=source)


def fetch_gateway_metrics():
    if not LLM_API_URL:
        return None
    try:
        response = requests.get(f"{LLM_API_URL}/metrics/summary", headers=gateway_headers(), timeout=3)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def ollama_tags():
    cfg = current_config()
    if cfg["provider"] == "ollama":
        response = requests.get(f"{cfg['base_url']}/api/tags", timeout=5)
    else:
        response = requests.get(f"{cfg['base_url']}/v1/models", timeout=5,
            headers={"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {})
    response.raise_for_status()
    return response.json()


def extract_json(text):
    text = text.strip()
    match = re.search(r"```(?:json)?\\s*(\\{.*?\\})\\s*```", text, re.S | re.I)
    if match:
        text = match.group(1)
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start:end + 1]
    return json.loads(text)
