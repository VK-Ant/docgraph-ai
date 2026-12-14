from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_telemetry_console_export_is_opt_in():
    source = (ROOT / "observability" / "telemetry.py").read_text(encoding="utf-8")
    assert 'os.getenv("OTEL_CONSOLE_EXPORT", "false")' in source
    assert "elif console_export:" in source


def test_environment_templates_disable_console_export_by_default():
    for name in (".env.example", ".env.docker.example"):
        content = (ROOT / name).read_text(encoding="utf-8")
        assert "OTEL_CONSOLE_EXPORT=false" in content
