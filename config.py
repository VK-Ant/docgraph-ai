"""Runtime configuration. Values can be overridden with environment variables."""
import os

from dotenv import load_dotenv

# Local runs load .env from the project working directory. Existing process
# environment variables always take precedence over values in the file.
load_dotenv(override=False)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
# In the Docker Compose profile, localhost means the current container. Ollama
# normally runs on the Windows host, so resolve the host-gateway name instead.
# Kubernetes deployments are deliberately unaffected; they use their Service DNS.
if os.getenv("DOCGRAPH_DOCKER_COMPOSE", "").strip().lower() in {"1", "true", "yes"}:
    from urllib.parse import urlsplit, urlunsplit
    _parts = urlsplit(LLM_BASE_URL)
    if _parts.hostname in {"localhost", "127.0.0.1", "::1"}:
        _netloc = "host.docker.internal" + (f":{_parts.port}" if _parts.port else "")
        LLM_BASE_URL = urlunsplit((_parts.scheme or "http", _netloc, _parts.path, _parts.query, _parts.fragment)).rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "nemotron-mini:latest"))
# Keep legacy Adaptive Intelligence / Ollama clients aligned with the resolved endpoint.
os.environ.setdefault("OLLAMA_BASE_URL", LLM_BASE_URL)
os.environ.setdefault("OLLAMA_HOST", LLM_BASE_URL)
os.environ.setdefault("OLLAMA_MODEL", LLM_MODEL)
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", os.getenv("OLLAMA_TIMEOUT", "180")))
LLM_API_URL = os.getenv("LLM_API_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_COST_PER_1K_INPUT_TOKENS = float(os.getenv("LLM_COST_PER_1K_INPUT_TOKENS", "0"))
LLM_COST_PER_1K_OUTPUT_TOKENS = float(os.getenv("LLM_COST_PER_1K_OUTPUT_TOKENS", "0"))
METRICS_FILE = os.getenv("METRICS_FILE", "data/telemetry/llm_metrics.jsonl")
OTEL_EXPORTER_OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").rstrip("/")
GATEWAY_API_TOKEN = os.getenv("GATEWAY_API_TOKEN", "")
LLM_ALLOWED_BASE_URLS = tuple(u.strip().rstrip("/") for u in os.getenv("LLM_ALLOWED_BASE_URLS", "").split(",") if u.strip())

# Backward-compatible aliases used by the original application.
OLLAMA_BASE_URL = LLM_BASE_URL
OLLAMA_MODEL = LLM_MODEL
OLLAMA_TIMEOUT = LLM_TIMEOUT

GRAPH_MAX_NODES = int(os.getenv("GRAPH_MAX_NODES", "250"))
GRAPH_DEFAULT_HOPS = int(os.getenv("GRAPH_DEFAULT_HOPS", "2"))
TOP_K_RECORDS = int(os.getenv("TOP_K_RECORDS", "12"))
CORPUS_DIR = os.getenv("CORPUS_DIR", "data/uploads")
TEXT_DIR = os.getenv("TEXT_DIR", "data/text")
RECORD_DIR = os.getenv("RECORD_DIR", "data/records")
