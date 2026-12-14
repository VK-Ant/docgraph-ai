<p align="center">
  <img src="assets/docgraph-ai-hero.webp" alt="DocGraph AI — Modular Document Intelligence and GraphRAG Platform" width="100%">
</p>

<h1 align="center">DocGraph AI</h1>
<p align="center"><strong>Modular Document Intelligence & GraphRAG Platform</strong></p>
<p align="center">Extract · Reason · Evaluate · Deploy</p>

<p align="center">
  <strong>Open-source, production-oriented application foundation</strong> for document intelligence, evidence-grounded retrieval, pluggable LLM inference, benchmarking, and container orchestration.
</p>

---

## Overview

DocGraph AI combines invoice/document extraction, knowledge-graph relationships, evidence-grounded question answering, human review, evaluation, and runtime audit. It supports independently configured inference endpoints for **Ollama, vLLM, and SGLang**.

The application uses a Streamlit user interface and a FastAPI inference gateway. The frontend and backend can be run as separate processes, Docker Compose services, and Kubernetes Deployments/Services.

> **Release status:** v1.0.4 is a production-oriented development release. The included Docker and Kubernetes manifests are deployment examples, not a claim of complete production hardening. Validate security, storage, networking, availability, load, and recovery requirements before production use.

## Hero and capabilities

The hero image above is included locally at `assets/docgraph-ai-hero.webp`, so GitHub renders it without relying on an external image host.

- GraphRAG document workflow with knowledge-graph relationships and evidence-grounded QA.
- Ollama native API and OpenAI-compatible vLLM/SGLang endpoints.
- Active inference provider selection, enable/disable guard, and connection test in the Streamlit Model settings.
- FastAPI inference gateway with health, generation, and metrics endpoints.
- Benchmark CLI with JSON/CSV output, warm-ups, median and P95 latency.
- Lightweight request metrics and optional OpenTelemetry instrumentation.
- Separate frontend/backend Docker Compose services and Kubernetes Deployments/Services.

Prometheus, Grafana, Loki, and an OpenTelemetry Collector are not required or deployed by default.

## Architecture

```text
                         Browser
                            |
                            v
              +---------------------------+
              | FRONTEND                  |
              | Streamlit UI :8501        |
              | Document workflow + UI   |
              +-------------+-------------+
                            |
                    HTTP / API calls
                            |
                            v
              +---------------------------+
              | BACKEND                  |
              | FastAPI gateway :8000    |
              | /health                  |
              | /api/llm/generate        |
              | /metrics/summary         |
              +-------------+-------------+
                            |
                 Provider adapter layer
            +---------------+----------------+
            |               |                |
            v               v                v
        Ollama            vLLM            SGLang
      native API      OpenAI-compatible  OpenAI-compatible
            |               |                |
            +---------------+----------------+
                            |
                    Model inference
```

**Deployment boundary:** the Streamlit frontend and FastAPI gateway are separate application workloads. Ollama, vLLM, and SGLang are independent inference services. They are not automatically installed inside either application container. Configure one reachable inference endpoint at a time for this sample deployment.

**Current application boundary:** document ingestion, GraphRAG retrieval, review, and evaluation orchestration still run in the Streamlit application (`app.py`). FastAPI is currently the inference gateway and metrics API; it is not yet the complete document-processing backend. This is documented intentionally rather than presenting the architecture as a fully separated domain backend.

## Repository layout

```text
DocGraph-AI/
├── app.py
├── api/                    # FastAPI inference gateway
├── llm/                    # Ollama, vLLM, SGLang provider adapter
├── graph/                  # Knowledge graph construction
├── ingestion/              # Document/PDF ingestion
├── extraction/             # Invoice/document extraction
├── retrieval/               # Retrieval and query routing
├── evaluation/              # Evaluation helpers
├── observability/           # Metrics and OpenTelemetry
├── antguard/                # Runtime audit integration
├── ecosystem/               # Adaptive/document library adapters
├── assets/
│   └── docgraph-ai-hero.webp
├── deploy/kubernetes/       # Separate frontend/backend workloads
├── scripts/setup-env.ps1  # Safe .env template setup helper
├── tests/
├── benchmark.py
├── .env.example            # Local environment template
├── .env.docker.example     # Docker Desktop environment template
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 1. Environment setup and local Windows run

All runtime settings are centralized in `.env`. The repository includes separate templates for local Python and Docker Desktop. **Do not commit your real `.env` file.** It is excluded by `.gitignore`.

### 1.1 Prerequisites

- Windows 10/11 and PowerShell 5.1 or PowerShell 7.
- Python 3.11 recommended.
- One inference server: Ollama, vLLM, or SGLang. Start only one model server at a time on a memory-constrained GPU.
- A model downloaded/served by that inference server.

### 1.2 Create the environment file

From the extracted `DocGraph-AI` project root:

```powershell
# Local Python profile
.\scripts\setup-env.ps1 -Profile Local
notepad .env
```

Alternative without the helper script:

```powershell
Copy-Item .env.example .env
notepad .env
```

If `.env` already exists, the setup script stops instead of overwriting your settings. Use `-Force` only when you intentionally want to replace it.

### 1.3 Select one inference engine

Edit these three required provider settings in `.env`. Choose one row only; do not run all model servers simultaneously on a laptop GPU.

| Engine | `LLM_PROVIDER` | Local `LLM_BASE_URL` | `LLM_MODEL` |
|---|---|---|---|
| Ollama | `ollama` | `http://localhost:11434` | Exact local tag, e.g. `nemotron-mini:latest` |
| vLLM | `vllm` | `http://localhost:8000` | Exact model ID returned by `/v1/models` |
| SGLang | `sglang` | `http://localhost:30000` | Exact model ID returned by `/v1/models` |

Example for your Ollama profile:

```dotenv
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=nemotron-mini:latest
LLM_TIMEOUT=180
LLM_API_URL=
```

For vLLM or SGLang, change provider, base URL, and model ID. Discover the served model ID with:

```powershell
# vLLM
curl.exe http://localhost:8000/v1/models
# SGLang
curl.exe http://localhost:30000/v1/models
# Ollama
curl.exe http://localhost:11434/api/tags
```

### 1.4 Environment variable reference

| Variable | Required | Meaning / example |
|---|---|---|
| `LLM_PROVIDER` | Yes | `ollama`, `vllm`, or `sglang` |
| `LLM_BASE_URL` | Yes | Inference server base URL; no trailing slash required |
| `LLM_MODEL` | Yes | Exact model tag or served model ID |
| `LLM_TIMEOUT` | No | Request timeout in seconds; default `180` |
| `LLM_API_URL` | No | FastAPI gateway URL; blank means direct provider calls |
| `LLM_API_KEY` | No | Bearer key for an inference server that requires one; backend only |
| `GATEWAY_API_TOKEN` | Recommended for shared deployment | Shared frontend-to-FastAPI bearer token; blank disables gateway auth for local development |
| `LLM_ALLOWED_BASE_URLS` | No | Comma-separated exact base URLs accepted by the gateway; blank allows only `LLM_BASE_URL` |
| `LLM_COST_PER_1K_INPUT_TOKENS` | No | Your input-token cost per 1,000 tokens; default `0` |
| `LLM_COST_PER_1K_OUTPUT_TOKENS` | No | Your output-token cost per 1,000 tokens; default `0` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | No | OTLP/HTTP collector base URL, e.g. `http://localhost:4318`; blank disables telemetry export by default; set `OTEL_CONSOLE_EXPORT=true` only for local console diagnostics |
| `METRICS_FILE` | No | JSONL metrics file path; default `data/telemetry/llm_metrics.jsonl` |
| `GRAPH_MAX_NODES` | No | Graph size limit; default `250` |
| `GRAPH_DEFAULT_HOPS` | No | Default graph traversal depth; default `2` |
| `TOP_K_RECORDS` | No | Retrieval result count; default `12` |
| `CORPUS_DIR` | No | Uploaded corpus directory; default `data/uploads` |
| `TEXT_DIR` | No | Extracted text directory; default `data/text` |
| `RECORD_DIR` | No | Structured records directory; default `data/records` |

**Gateway allowlist rule:** when the Streamlit UI sends a provider/base URL through FastAPI, the requested base URL must exactly match `LLM_BASE_URL` or one of the comma-separated `LLM_ALLOWED_BASE_URLS` entries. Example: `LLM_ALLOWED_BASE_URLS=http://localhost:11434,http://localhost:8000,http://localhost:30000`. Only add endpoints you trust. Do not use wildcards.

**Secrets:** generate a gateway token with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep `GATEWAY_API_TOKEN` and `LLM_API_KEY` private. Do not paste real keys into README, screenshots, GitHub issues, or committed YAML.

### 1.5 Install Python dependencies and run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The application loads `.env` automatically at startup through `python-dotenv`. Existing PowerShell/process environment variables take precedence over `.env`. If you edit `.env` while processes are running, stop and restart those processes. You can confirm the installed loader with `python -c "from dotenv import load_dotenv; print('python-dotenv ready')"`.

Start Streamlit:

```powershell
streamlit run app.py
```

Open `http://localhost:8501`. In **Settings → Model**, select the provider, endpoint and model, leave the engine enabled, and click **Test connection**. The model-list check verifies endpoint reachability; it does not prove that a long generation fits available GPU memory.

### 1.6 Run the FastAPI backend as a separate local process

Open a second PowerShell window in the project root, activate the same virtual environment, and run:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn api.main:app --host 0.0.0.0 --port 8001
```

Set `LLM_API_URL=http://localhost:8001` in `.env` before launching the Streamlit process to route inference through FastAPI. The backend uses its own `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, and allowlist settings. For a shared local frontend/backend setup, set the same `GATEWAY_API_TOKEN` in the environment of both processes.

Health/docs endpoints: `http://localhost:8001/health` and `http://localhost:8001/docs`.

## 2. Docker Compose — separate frontend and backend

Docker Desktop on Windows can reach a model server running on the Windows host using `host.docker.internal`.

```powershell
.\scripts\setup-env.ps1 -Profile Docker
notepad .env
```

Alternative: `Copy-Item .env.docker.example .env`. The Docker template uses `host.docker.internal` because containers must reach the inference server on the Windows host.

Example `.env` values when Ollama runs on the Windows host:

```dotenv
LLM_PROVIDER=ollama
LLM_BASE_URL=http://host.docker.internal:11434
LLM_MODEL=nemotron-mini:latest
LLM_TIMEOUT=180
GATEWAY_API_TOKEN=
LLM_ALLOWED_BASE_URLS=
```

Start both application services:

```powershell
docker compose up --build -d
docker compose ps
```

- Frontend: `http://localhost:8501`
- Backend API: `http://localhost:8001/docs`

The Compose file defines separate `frontend` and `backend` services. Both reuse the same application image but start different commands. The backend maps host port `8001` to container port `8000`, avoiding a collision with your vLLM server on host port `8000`. The inference engine remains a separate service and is not bundled into the application image.

Stop:

```powershell
docker compose down
```

Optional GPU telemetry override (requires compatible Docker GPU support):

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
```

This optional override exposes GPU devices to the backend container for telemetry. It does not deploy an LLM model server.

## 3. Kubernetes — deploy and validate the actual workloads

This is the primary deployment demonstration for this repository. The Kubernetes application layer is split into two independent workloads:

| Workload | Kubernetes resources | Container process | Internal port |
|---|---|---|---:|
| Frontend | `frontend` Deployment + Service | Streamlit (`app.py`) | 8501 |
| Backend | `backend` Deployment + Service | FastAPI (`api.main:app`) | 8000 |

Both Deployments use the same versioned application image but run different commands. The frontend calls the backend using the in-cluster Service DNS name `http://backend:8000`. The inference engine is a separate service; it is not installed in either application container.

### Prerequisites (Windows + Docker Desktop + kind)

Install and start:

- Docker Desktop with the Linux container engine enabled.
- `kubectl`.
- `kind`.
- PowerShell 5.1 or PowerShell 7.

Verify the tools before deployment:

```powershell
docker version
kind version
kubectl version --client
```

### Step 1 — configure Kubernetes environment and secret

Kubernetes does **not** read the local `.env` file automatically. Non-secret settings belong in `deploy/kubernetes/configmap.yaml`; credentials belong in a Kubernetes Secret. The checked-in `secret.example.yaml` is a template only and must not be applied unchanged.

For the initial infrastructure-only deployment, the default ConfigMap can be left as-is. The app and API health checks do not require a running model server. For real inference, edit `deploy/kubernetes/configmap.yaml` and set `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_ALLOWED_BASE_URLS` to the exact endpoint reachable **from the backend Pod**. The checked-in example uses `http://ollama:11434` as a placeholder Service DNS name; this repository does not create an Ollama Service. `localhost` inside a Pod refers to that Pod, not Windows and not a separate inference container.

Create a gateway token and Kubernetes Secret (PowerShell):

```powershell
$token = python -c "import secrets; print(secrets.token_urlsafe(32))"
kubectl create namespace docgraph-ai --dry-run=client -o yaml | kubectl apply -f -
kubectl -n docgraph-ai create secret generic docgraph-ai-secrets `
  --from-literal=GATEWAY_API_TOKEN=$token `
  --dry-run=client -o yaml | kubectl apply -f -
```

If your inference endpoint requires an API key, add it to the same Secret (do not put it in ConfigMap):

```powershell
kubectl -n docgraph-ai create secret generic docgraph-ai-secrets `
  --from-literal=GATEWAY_API_TOKEN=$token `
  --from-literal=LLM_API_KEY='YOUR_PROVIDER_KEY' `
  --dry-run=client -o yaml | kubectl apply -f -
```

Use one of these Secret commands, not both. The manifests reference this Secret as optional for local smoke tests; creating it enables gateway authentication. The same Secret is mounted into frontend and backend so the frontend can authenticate to the gateway. The provider API key is consumed by the backend; avoid exposing it in client-side code or browser logs. Restart the Deployments after changing ConfigMap or Secret values:

```powershell
kubectl -n docgraph-ai rollout restart deployment/backend deployment/frontend
```

### Step 2 — build, load, deploy, and wait for readiness

From the repository root:

```powershell
.\scripts\kind-deploy.ps1
```

The script:

1. Checks that Docker, kind, and kubectl are installed and Docker Desktop is running.
2. Creates the `docgraph-ai` kind cluster if it does not exist.
3. Builds `docgraph-ai:1.0.4` from the repository Dockerfile.
4. Loads the image into the kind node (no registry push required).
5. Applies the Kubernetes Kustomize directory.
6. Waits for the backend and frontend Deployments to complete their rollouts.
7. Prints Deployments, Pods, Services, and PVC status.

Equivalent manual commands:

```powershell
kind create cluster --name docgraph-ai
docker build -t docgraph-ai:1.0.4 .
kind load docker-image docgraph-ai:1.0.4 --name docgraph-ai
kubectl apply -k deploy/kubernetes
kubectl -n docgraph-ai rollout status deployment/backend --timeout=180s
kubectl -n docgraph-ai rollout status deployment/frontend --timeout=180s
kubectl -n docgraph-ai get deployments,pods,services,pvc -o wide
```

### Step 3 — run Kubernetes smoke tests

```powershell
.\scripts\kind-smoke-test.ps1
```

The smoke test waits for both Deployments, creates temporary port-forwards, and checks:

- FastAPI `GET /health` through the backend Service.
- Streamlit `GET /_stcore/health` through the frontend Service.

Expected result: both checks print `PASS` and the script ends with `Kubernetes smoke tests passed.` This verifies the deployed Pods and Services, not just a local `streamlit run` process.

### Step 4 — test a real inference request (optional)

First make sure one inference engine is running and reachable from the backend Pod. Configure the exact URL in `LLM_BASE_URL` / `LLM_ALLOWED_BASE_URLS` in the ConfigMap and re-apply:

```powershell
kubectl apply -k deploy/kubernetes
kubectl -n docgraph-ai rollout restart deployment/backend
kubectl -n docgraph-ai rollout status deployment/backend --timeout=180s
```

Then run the smoke test with the provider endpoint and model ID that the backend Pod can reach:

```powershell
.\scripts\kind-smoke-test.ps1 -TestInference -Provider sglang -InferenceBaseUrl "http://<reachable-sglang-service>:30000" -Model "<served-model-id>"
```

Use `ollama`, `vllm`, or `sglang` as the provider. If `GATEWAY_API_TOKEN` is configured in the Kubernetes Secret, also set the same token in the current PowerShell session before running the test:

```powershell
$env:GATEWAY_API_TOKEN = "<same-token-configured-in-Kubernetes>"
```

The inference test sends a real prompt through the Kubernetes backend API. A passing infrastructure smoke test alone does not claim that the model endpoint or document-processing workflow has been integration-tested.

### Step 5 — inspect logs and troubleshoot

```powershell
kubectl -n docgraph-ai get pods -o wide
kubectl -n docgraph-ai describe pods
kubectl -n docgraph-ai logs deployment/backend --tail=200
kubectl -n docgraph-ai logs deployment/frontend --tail=200
kubectl -n docgraph-ai get endpoints
```

Common causes:

- `ImagePullBackOff`: image was not loaded into the correct kind cluster, or the image tag differs from the Deployment.
- `CrashLoopBackOff`: inspect the corresponding Deployment logs and missing environment variables.
- Backend `/health` works but inference fails: the backend cannot reach the configured engine, the model ID is wrong, or the selected endpoint is not in `LLM_ALLOWED_BASE_URLS`.
- `Pending` PVC: inspect `kubectl -n docgraph-ai describe pvc docgraph-ai-data` and the kind storage provisioner.
- `localhost` inference URL: inside a Pod, localhost refers to that Pod, not Windows or another container.

### Inference engines are separate from the application Deployments

The base Kubernetes manifests deploy only DocGraph AI frontend and backend. They do not start Ollama, vLLM, or SGLang. For Kubernetes-to-inference networking, use an inference Service in the cluster or a stable endpoint reachable from the backend Pod. Docker Desktop host-published ports are not automatically equivalent to Kubernetes Service DNS; verify reachability from the cluster before the real inference test.

### Cleanup

Remove the application resources but keep the kind cluster:

```powershell
.\scripts\kind-cleanup.ps1
```

Remove the application resources and the cluster:

```powershell
.\scripts\kind-cleanup.ps1 -DeleteCluster
```

### Kubernetes production boundary

The included kind manifests are a single-node development/demo topology: one replica per service, ClusterIP Services, a local `ReadWriteOnce` PVC, and no Ingress/TLS. They demonstrate independently deployed frontend/backend workloads and service discovery. Before a production cluster rollout, add cluster-specific storage/backup, Ingress/TLS, NetworkPolicies, secret management, autoscaling, PodDisruptionBudgets, resource tuning, image scanning, and multi-node failure testing.

## 4. LLM inference benchmark

The benchmark makes sequential requests to the configured provider and writes JSON/CSV results. It reports end-to-end request latency, warm-up count, measured run count, median, and P95. It does not claim TTFT/TPOT or controlled concurrent-load measurements.

vLLM:

```powershell
python benchmark.py --provider vllm --base-url http://localhost:8000 --model Qwen/Qwen2.5-1.5B-Instruct --runs 10 --warmup 2 --context-label "short-prompt" --thinking not_applicable --out reports/vllm-short
```

Ollama:

```powershell
python benchmark.py --provider ollama --base-url http://localhost:11434 --model nemotron-mini:latest --runs 10 --warmup 2 --out reports/ollama-short
```

SGLang:

```powershell
python benchmark.py --provider sglang --base-url http://localhost:30000 --model Qwen/Qwen2.5-1.5B-Instruct --runs 10 --warmup 2 --out reports/sglang-short
```

For a fair comparison, keep model, quantization, hardware, prompt/context, temperature, warm-ups, and run count aligned. On an 8 GB VRAM laptop, stop one model server before starting another; do not load Ollama, vLLM, and SGLang models simultaneously unless memory capacity permits.

## 5. Metrics and observability

The Operations dashboard and metrics module can report:

- Request count and success/error rates.
- Average, P50, P95, and P99 request latency.
- Token throughput when the provider returns token usage.
- Estimated cost when your own per-1K-token rates are configured.
- NVIDIA GPU utilization/VRAM/temperature/power when NVML is installed and GPU access is available.
- Recent request metadata and JSONL export.

Set `LLM_COST_PER_1K_INPUT_TOKENS` and `LLM_COST_PER_1K_OUTPUT_TOKENS` to your own rate card. Zero means no rate has been configured; it does not mean inference is free.

OpenTelemetry instrumentation is optional. No collector, Prometheus, Grafana, or Loki is required for local use. Set `OTEL_EXPORTER_OTLP_ENDPOINT` only when an OTLP-compatible collector is available.

## 6. Tests and validation

Install the development dependencies and run the Python suite:

```powershell
pip install -r requirements-dev.txt
.\scripts\run-tests.ps1
```

Or run directly:

```powershell
python -m compileall -q api app.py benchmark.py config.py context_engineering.py extraction graph ingestion llm observability retrieval
python -m pytest -q
```

The suite covers provider request construction, API authentication/endpoint allowlisting, extraction regressions, benchmark helpers, review/feedback behavior, and Kubernetes manifest structure (separate frontend/backend Deployments, Services, probes, image tags, and Kustomize resources). Provider unit tests mock HTTP responses and do not require a running model server.

For the deployed Kubernetes smoke test, run `scripts/kind-deploy.ps1` followed by `scripts/kind-smoke-test.ps1`. To test an actual model request through the deployed FastAPI backend, use the optional `-TestInference` arguments documented above. CI runs the Python tests and manifest checks on pushes and pull requests. A passing unit/manifest suite does not replace an actual kind run, model integration, load, security, or disaster-recovery testing.

## 7. Security and data handling

- Set a strong `GATEWAY_API_TOKEN` for shared deployments. When set, gateway endpoints other than `/health` require a Bearer token.
- `LLM_ALLOWED_BASE_URLS` restricts which inference base URLs the gateway can call; the configured `LLM_BASE_URL` is always included.
- Keep upstream API keys server-side in environment variables or Kubernetes Secrets.
- Never commit `.env`, credentials, uploaded documents, extracted customer data, telemetry containing sensitive data, or generated audit records.
- Review the included third-party and AntGuard license notices before publishing. Add/retain a root `LICENSE` only after confirming the intended license for the complete repository and all bundled components.

## 8. Known boundaries and production-readiness checklist

This release is a useful public engineering/demo project and production-oriented foundation, but not a fully hardened production service.

Before production use, complete and validate at least:

- [ ] Confirm licensing and add the appropriate root `LICENSE`.
- [ ] Use a secret manager/Kubernetes Secrets and rotate credentials.
- [ ] Configure TLS/Ingress and network policies.
- [ ] Choose production-grade persistent storage, backup, and restore.
- [ ] Test concurrent requests, queueing, timeouts, retries, and rate limits.
- [ ] Add CI, dependency/security scanning, image scanning, and release automation.
- [ ] Validate multi-replica behavior and shared state; current sample uses a shared local data volume.
- [ ] Run end-to-end tests with the actual inference engine and representative documents.
- [ ] Review privacy, retention, and audit-log policies.

## Validation record

See [`VALIDATION.md`](VALIDATION.md) for the exact checks executed for this release and the checks that still need to be run on a Docker Desktop/kind machine. This distinction is intentional: unit and YAML tests do not prove that a live cluster or external inference endpoint has been exercised.

## License

See the repository license and third-party notices. Do not assume that every bundled component shares the same license until reviewed.

**Docker endpoint safety:** the Compose services set `DOCGRAPH_DOCKER_COMPOSE=1`. If an older `.env` still contains `LLM_BASE_URL=http://localhost:11434`, the application automatically resolves it to `http://host.docker.internal:11434` inside the Compose containers. The Streamlit Model panel displays the resolved endpoint, and **Test connection** checks that configured provider endpoint. This behavior is limited to the Compose profile; Kubernetes keeps using its explicitly configured Service DNS name.


### v1.0.7 inference monitoring note

Adaptive Intelligence may use legacy Ollama environment variables independently of DocGraph's provider adapter. Docker Compose now supplies `OLLAMA_BASE_URL`, `OLLAMA_HOST`, and `OLLAMA_MODEL` from the selected DocGraph configuration. Adaptive query calls are also recorded in the local metrics store. Token counts are populated only when the installed Adaptive Intelligence version returns usage metadata; otherwise the metrics row marks token usage as unavailable.


## Document AI modes and observability (v1.0.8)

- **Fast extraction** uses deterministic PDF text extraction and field rules; it does not call an LLM for extraction.
- **Deep extraction** uses deterministic extraction plus an actual selected-provider LLM extraction call for each uncached document. Deep extraction is the default. It runs one document at a time to reduce local GPU contention.
- **RAG answer generation** retrieves document/graph evidence and, by default, calls the selected LLM to synthesize a grounded answer. Turn off **Always use selected LLM for final answer** only when deterministic-only behavior is desired.
- Operations separates LLM request metrics from local pipeline-stage timing records. Missing provider token metadata is marked unavailable, not fabricated.

### OpenTelemetry (local-first)

The Python OpenTelemetry SDK is included. No Jaeger, Prometheus, Grafana, or collector is required for the default local setup. Pipeline stage timings are also persisted to `data/telemetry/pipeline_spans.jsonl`; inference request/token records are persisted to `data/telemetry/llm_metrics.jsonl`.

To debug spans locally, set `OTEL_CONSOLE_EXPORT=true` in `.env`. For a future OTLP collector, set `OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector-host>:4318`. Jaeger/Prometheus can be added later if the deployment needs centralized trace search or metric scraping.


### RAG implementation boundary

The current query path uses DocGraph AI's in-project record search, graph expansion, evidence-context builder, and selected-LLM synthesis. `ecosystem/docqwise_adapter.py` currently reports whether the DocQWise package is installed but deliberately does not call an undocumented DocQWise API. Do not interpret the package-installed status as proof that DocQWise's own RAG runtime is executing. A dedicated DocQWise adapter can be wired when its installed version's documented API contract is pinned and tested.
