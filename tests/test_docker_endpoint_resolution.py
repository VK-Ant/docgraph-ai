import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_base_url(extra_env):
    env = os.environ.copy()
    for key in ("LLM_BASE_URL", "OLLAMA_BASE_URL", "DOCGRAPH_DOCKER_COMPOSE"):
        env.pop(key, None)
    env.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", "import config; print(config.LLM_BASE_URL)"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True,
    )
    return result.stdout.strip().splitlines()[-1]


def test_compose_rewrites_loopback_to_windows_host_gateway():
    assert _load_base_url({
        "DOCGRAPH_DOCKER_COMPOSE": "1",
        "LLM_BASE_URL": "http://localhost:11434",
    }) == "http://host.docker.internal:11434"


def test_compose_preserves_non_loopback_provider_endpoint():
    assert _load_base_url({
        "DOCGRAPH_DOCKER_COMPOSE": "1",
        "LLM_BASE_URL": "http://vllm:8000",
    }) == "http://vllm:8000"


def test_kubernetes_or_local_runtime_does_not_rewrite_loopback():
    assert _load_base_url({
        "LLM_BASE_URL": "http://localhost:11434",
    }) == "http://localhost:11434"
