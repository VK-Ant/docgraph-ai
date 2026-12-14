from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "deploy" / "kubernetes"


def load_documents(filename):
    return [doc for doc in yaml.safe_load_all((K8S / filename).read_text(encoding="utf-8")) if doc]


def test_frontend_and_backend_are_independent_deployments_and_services():
    frontend_docs = load_documents("frontend.yaml")
    backend_docs = load_documents("backend.yaml")
    frontend_deploy = next(d for d in frontend_docs if d["kind"] == "Deployment")
    backend_deploy = next(d for d in backend_docs if d["kind"] == "Deployment")
    frontend_service = next(d for d in frontend_docs if d["kind"] == "Service")
    backend_service = next(d for d in backend_docs if d["kind"] == "Service")

    assert frontend_deploy["metadata"]["name"] == "frontend"
    assert backend_deploy["metadata"]["name"] == "backend"
    assert frontend_deploy["spec"]["template"]["spec"]["containers"][0]["command"][0] == "streamlit"
    assert backend_deploy["spec"]["template"]["spec"]["containers"][0]["command"][0] == "uvicorn"
    assert frontend_service["spec"]["selector"] == {"app": "frontend"}
    assert backend_service["spec"]["selector"] == {"app": "backend"}
    assert frontend_deploy["spec"]["template"]["spec"]["containers"][0]["ports"][0]["containerPort"] == 8501
    assert backend_deploy["spec"]["template"]["spec"]["containers"][0]["ports"][0]["containerPort"] == 8000


def test_both_deployments_use_the_release_image_and_health_probes():
    for filename in ("frontend.yaml", "backend.yaml"):
        deployment = load_documents(filename)[0]
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        assert container["image"] == "docgraph-ai:1.0.4"
        assert container["readinessProbe"]["httpGet"]["path"]
        assert container["livenessProbe"]["httpGet"]["path"]


def test_kustomization_references_all_required_resources():
    resources = yaml.safe_load((K8S / "kustomization.yaml").read_text(encoding="utf-8"))["resources"]
    for required in ("namespace.yaml", "configmap.yaml", "pvc.yaml", "backend.yaml", "frontend.yaml"):
        assert required in resources
        assert (K8S / required).is_file()


def test_no_real_secret_is_committed():
    secret = K8S / "secret.yaml"
    assert not secret.exists()
    example = (K8S / "secret.example.yaml").read_text(encoding="utf-8")
    assert "REPLACE_WITH_A_LONG_RANDOM_TOKEN" in example


def test_compose_defines_separate_frontend_and_backend_services():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert set(compose["services"]) >= {"frontend", "backend"}
    frontend_command = compose["services"]["frontend"]["command"]
    backend_command = compose["services"]["backend"]["command"]
    frontend_command = frontend_command if isinstance(frontend_command, str) else " ".join(frontend_command)
    backend_command = backend_command if isinstance(backend_command, str) else " ".join(backend_command)
    assert "streamlit" in frontend_command
    assert "uvicorn" in backend_command
    assert compose["services"]["backend"]["ports"] == ["8001:8000"]
