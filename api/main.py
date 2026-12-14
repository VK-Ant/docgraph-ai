"""FastAPI inference gateway for the Streamlit frontend.

Security model:
- If GATEWAY_API_TOKEN is set, every endpoint except /health requires
  `Authorization: Bearer <token>`.
- The gateway only talks to inference endpoints listed in LLM_ALLOWED_BASE_URLS
  (default: the server's own LLM_BASE_URL). Callers cannot point it at arbitrary
  hosts, and cannot supply their own upstream API key.
"""
import hmac
import logging
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from config import LLM_BASE_URL
from llm.ollama import ask_direct, configure_provider
from observability.metrics import snapshot, gpu_snapshot, system_snapshot
from observability.telemetry import setup_telemetry

setup_telemetry("docgraph-ai-api")
log = logging.getLogger("docgraph-ai-api")

ALLOWED_PROVIDERS = {"ollama", "vllm", "sglang"}


def _allowed_base_urls():
    raw = os.getenv("LLM_ALLOWED_BASE_URLS", "")
    urls = {u.strip().rstrip("/") for u in raw.split(",") if u.strip()}
    urls.add(LLM_BASE_URL.rstrip("/"))
    return urls


def require_token(authorization: str | None = Header(default=None)):
    token = os.getenv("GATEWAY_API_TOKEN", "")
    if not token:
        return  # auth disabled (local development only)
    supplied = (authorization or "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API token",
                            headers={"WWW-Authenticate": "Bearer"})


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=200_000)
    system: str = Field(default="", max_length=50_000)
    model: str | None = Field(default=None, max_length=200)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    provider: str | None = None
    base_url: str | None = None
    source: str = Field(default="llm_adapter", max_length=100)


app = FastAPI(title="DocGraph AI API", version="1.0.8")

try:
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    FastAPIInstrumentor.instrument_app(app)
except Exception:
    pass

if not os.getenv("GATEWAY_API_TOKEN"):
    log.warning("GATEWAY_API_TOKEN is not set: the API is unauthenticated. Set it for any shared deployment.")


@app.get("/health")
def health():
    return {"status": "ok", "service": "docgraph-ai-api"}


@app.get("/metrics/summary", dependencies=[Depends(require_token)])
def metrics_summary():
    return {"metrics": snapshot(), "gpu": gpu_snapshot(), "system": system_snapshot()}


@app.post("/api/llm/generate", dependencies=[Depends(require_token)])
def generate(request: GenerateRequest):
    provider = (request.provider or "").lower() or None
    if provider and provider not in ALLOWED_PROVIDERS:
        raise HTTPException(status_code=400, detail=f"Unsupported provider: {provider}")
    base_url = request.base_url.rstrip("/") if request.base_url else None
    if base_url and base_url not in _allowed_base_urls():
        raise HTTPException(status_code=400, detail="base_url is not in the gateway allowlist (LLM_ALLOWED_BASE_URLS)")
    try:
        configure_provider(provider=provider, base_url=base_url, model=request.model)
        response = ask_direct(request.prompt, request.system, request.model, request.temperature,
                              source=request.source)
        return {"response": response}
    except Exception as exc:
        log.exception("Inference request failed")
        raise HTTPException(status_code=502, detail=f"Inference provider request failed: {type(exc).__name__}") from exc
