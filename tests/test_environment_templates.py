from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _keys(path):
    keys = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            keys.add(line.split("=", 1)[0].strip())
    return keys


def test_local_and_docker_env_templates_cover_runtime_settings():
    required = {
        "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_TIMEOUT",
        "LLM_API_URL", "LLM_API_KEY", "GATEWAY_API_TOKEN",
        "LLM_ALLOWED_BASE_URLS", "LLM_COST_PER_1K_INPUT_TOKENS",
        "LLM_COST_PER_1K_OUTPUT_TOKENS", "OTEL_EXPORTER_OTLP_ENDPOINT",
        "METRICS_FILE", "GRAPH_MAX_NODES", "GRAPH_DEFAULT_HOPS",
        "TOP_K_RECORDS", "CORPUS_DIR", "TEXT_DIR", "RECORD_DIR",
    }
    assert required <= _keys(ROOT / ".env.example")
    assert required <= _keys(ROOT / ".env.docker.example")


def test_dotenv_dependency_and_safe_setup_helper_are_present():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    setup_script = ROOT / "scripts" / "setup-env.ps1"
    config = (ROOT / "config.py").read_text(encoding="utf-8")
    assert "python-dotenv" in requirements
    assert setup_script.is_file()
    assert "load_dotenv(override=False)" in config


def test_populated_environment_and_kubernetes_secret_are_git_ignored():
    # A developer's local .env SHOULD exist after running setup-env.ps1.
    # The security requirement is that Git ignores it, not that it is absent.
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    ignored_patterns = {
        line.strip()
        for line in gitignore.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert ".env" in ignored_patterns
    assert "secret.yaml" in ignored_patterns

    # Existing local files are allowed; they must not be tracked by Git.
    import subprocess
    for relative_path in (".env", "deploy/kubernetes/secret.yaml"):
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative_path],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if (ROOT / relative_path).exists():
            assert result.returncode != 0, f"{relative_path} must not be tracked by Git"
