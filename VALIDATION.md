# v1.0.8 validation record

## Release workspace checks

| Check | Result | Notes |
|---|---|---|
| Python compilation | PASS | Application, API, LLM, extraction, observability, and ecosystem modules |
| Pytest | PASS — 36 tests | Existing suite plus Deep-mode LLM extraction behavior |
| OpenTelemetry | PASS | Local-first spans; optional OTLP exporter; no collector required |
| Docker Compose structure | PASS | Separate frontend/backend; shared telemetry volume paths |
| Kubernetes YAML | PASS | Existing manifests retained and parse-validated |
| ZIP integrity | PASS | Final release archive verified after packaging |

## Behavior in v1.0.8

- Fast extraction is deterministic and does not call an LLM.
- Deep extraction is AI-assisted and invokes the selected LLM for every uncached document with extractable text.
- Deep mode runs one document at a time to reduce GPU contention on local hardware.
- RAG answer generation defaults to retrieved-evidence + selected-LLM synthesis.
- The local Operations dashboard shows real LLM inference records and local pipeline-stage timings.
- Ollama usage metadata is used for prompt tokens, output tokens, load/prompt/generation/total durations. Unknown usage remains unknown.
- OpenTelemetry can export to console for debugging or OTLP when an endpoint is configured. Jaeger and Prometheus are optional future integrations and are not bundled.

## Not executed

Docker Engine, kind, and kubectl are not available in the build workspace. Therefore no live Docker image build or live Kubernetes deployment is claimed. Validate on the target Windows/Docker Desktop environment after extracting the ZIP.

## RAG integration boundary

The current query path uses DocGraph AI's in-project record search, graph expansion, and evidence-context builder, followed by selected-LLM synthesis. `ecosystem/docqwise_adapter.py` is a package-status/integration boundary and does not call an undocumented DocQWise runtime API. Do not interpret package installation status as proof that DocQWise's own runtime is executing.
