# Changelog

## 1.0.8
- Deep document extraction now explicitly invokes the selected LLM for every uncached document; Fast remains deterministic.
- RAG answer generation now defaults to a grounded selected-LLM synthesis step after retrieval, with an explicit deterministic-only toggle.
- Added local pipeline-stage timing records and OpenTelemetry spans for document parsing, extraction, and LLM generation.
- Captures Ollama prompt/generation token counts and provider timing metadata (load, prompt evaluation, generation, total duration).
- Added optional OpenTelemetry FastAPI/Requests instrumentation and OTLP export configuration. Jaeger and Prometheus are not required or bundled.
- Serializes Deep extraction requests to avoid concurrent GPU model pressure on local 8 GB GPUs.

## 1.0.7

- Fixed Adaptive Intelligence Ollama endpoint discovery in Docker Compose by aligning legacy Ollama environment variables with DocGraph provider configuration.
- Added inference instrumentation around Adaptive Intelligence query execution so request count, success/failure, and latency are recorded.
- Token usage is recorded when the installed Adaptive Intelligence response exposes usage metadata; unknown token counts are explicitly marked rather than fabricated.
- Metrics rows now identify their source and token-availability status.

# Changelog

## 1.0.6
- Fixed Docker Compose Ollama endpoint resolution: loopback endpoints are normalized to `host.docker.internal` for the marked Compose runtime.
- Kept Kubernetes inference Service DNS configuration independent from Docker Desktop host routing.
- Improved Streamlit header spacing, responsive layout, sidebar, controls, upload area, tabs, and status surfaces.
- Test connection clears cached reachability data before checking the currently selected provider endpoint.

# Changelog\n\n## 1.0.5\n- Fixed environment security test to allow a local, Git-ignored `.env` file.\n- Made OpenTelemetry console exporting opt-in to prevent pytest stdout-capture shutdown errors.\n- Documented OTLP and console-export configuration.\n\n## 1.0.4
- Added automatic `.env` loading for local runs using python-dotenv.
- Expanded local and Docker environment templates with every supported runtime setting.
- Added a PowerShell environment setup helper that avoids accidental overwrite.
- Documented local, Docker Compose, and Kubernetes environment boundaries and secret handling.
- Bumped application image and API version to 1.0.4.
- Added automated checks for environment-template completeness and secret-file exclusion.

# Changelog

## 1.0.3

- Renamed the public project presentation to DocGraph AI.
- Added the supplied DocGraph AI hero image to `assets/docgraph-ai-hero.webp` and embedded it in the README.
- Clarified the Streamlit frontend and FastAPI inference gateway deployment boundary.
- Updated Kubernetes namespace, ConfigMap, PVC references, and image tags for DocGraph AI.
- Expanded Windows, Docker Compose, kind Kubernetes, inference-provider, benchmark, security, and production-readiness guidance.
- Added a selected-provider enable/disable guard and a provider model-endpoint connection test in the Streamlit Model settings.
- Preserved the existing document workflow and provider adapter implementation.
