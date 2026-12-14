import importlib
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("METRICS_FILE", str(tmp_path / "m.jsonl"))
    monkeypatch.setenv("GATEWAY_API_TOKEN", "s3cret")
    import config
    importlib.reload(config)
    import api.main as main
    importlib.reload(main)
    return TestClient(main.app), main


def test_health_is_public(client):
    c, _ = client
    assert c.get("/health").status_code == 200


def test_protected_endpoints_require_token(client):
    c, _ = client
    assert c.get("/metrics/summary").status_code == 401
    assert c.post("/api/llm/generate", json={"prompt": "x"}).status_code == 401
    assert c.get("/metrics/summary", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/metrics/summary", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_arbitrary_base_url_is_rejected(client):
    c, _ = client
    r = c.post("/api/llm/generate", json={"prompt": "x", "base_url": "http://169.254.169.254"},
               headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 400


def test_unknown_provider_is_rejected(client):
    c, _ = client
    r = c.post("/api/llm/generate", json={"prompt": "x", "provider": "evil"},
               headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 400


def test_allowed_base_url_reaches_provider(client):
    c, main = client
    import config
    with patch.object(main, "ask_direct", return_value="ok") as m:
        r = c.post("/api/llm/generate", json={"prompt": "x", "base_url": config.LLM_BASE_URL},
                   headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 200 and r.json() == {"response": "ok"} and m.called
