"""OpenTelemetry instrumentation with local-first defaults.

No collector, Jaeger, or Prometheus is required. By default spans remain local
(no exporter). Set OTEL_CONSOLE_EXPORT=true for debugging, or
OTEL_EXPORTER_OTLP_ENDPOINT later when an OTLP collector is available.
"""
import os
import json
import time
import uuid
from datetime import datetime, timezone
from contextlib import contextmanager

_TRACER = None
_METER = None
_INSTRUMENTED_REQUESTS = False


def setup_telemetry(service_name="docgraph-ai"):
    global _TRACER, _METER, _INSTRUMENTED_REQUESTS
    try:
        from opentelemetry import trace, metrics
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
        from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader

        resource = Resource.create({
            "service.name": service_name,
            "service.version": os.getenv("DOCGRAPH_VERSION", "1.0.8"),
            "deployment.environment": os.getenv("DOCGRAPH_ENVIRONMENT", "local"),
        })
        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").rstrip("/")
        console_export = os.getenv("OTEL_CONSOLE_EXPORT", "false").lower() in {"1", "true", "yes", "on"}

        if trace.get_tracer_provider().__class__.__name__ == "ProxyTracerProvider":
            provider = TracerProvider(resource=resource)
            if endpoint:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
                trace_endpoint = endpoint if endpoint.endswith("/v1/traces") else endpoint + "/v1/traces"
                provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=trace_endpoint)))
            elif console_export:
                provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
            trace.set_tracer_provider(provider)

        if metrics.get_meter_provider().__class__.__name__ == "_ProxyMeterProvider":
            readers = []
            if endpoint:
                from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
                metric_endpoint = endpoint if endpoint.endswith("/v1/metrics") else endpoint + "/v1/metrics"
                readers.append(PeriodicExportingMetricReader(
                    OTLPMetricExporter(endpoint=metric_endpoint), export_interval_millis=30000))
            elif console_export:
                readers.append(PeriodicExportingMetricReader(ConsoleMetricExporter(), export_interval_millis=30000))
            metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=readers))

        _TRACER = trace.get_tracer(service_name)
        _METER = metrics.get_meter(service_name)
        if not _INSTRUMENTED_REQUESTS:
            try:
                from opentelemetry.instrumentation.requests import RequestsInstrumentor
                RequestsInstrumentor().instrument()
            except Exception:
                pass
            _INSTRUMENTED_REQUESTS = True
        return True
    except Exception:
        _TRACER = _METER = None
        return False


def get_tracer():
    if _TRACER is None:
        setup_telemetry()
    return _TRACER


def read_stage_spans(limit=500):
    path = os.getenv("PIPELINE_SPANS_FILE", "data/telemetry/pipeline_spans.jsonl")
    rows = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return rows[-limit:]


@contextmanager
def span(name, attributes=None):
    """Create an OTel span and persist a privacy-safe local stage timing record."""
    tracer = get_tracer()
    started = time.perf_counter()
    success, error = True, None
    current = None
    span_context = tracer.start_as_current_span(name) if tracer is not None else None
    try:
        if span_context is None:
            yield None
        else:
            with span_context as current:
                for key, value in (attributes or {}).items():
                    if value is not None:
                        try:
                            current.set_attribute(key, value)
                        except Exception:
                            pass
                yield current
    except Exception as exc:
        success, error = False, type(exc).__name__
        if current is not None:
            try:
                from opentelemetry.trace import Status, StatusCode
                current.set_status(Status(StatusCode.ERROR, error))
                current.record_exception(exc)
            except Exception:
                pass
        raise
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        path = os.getenv("PIPELINE_SPANS_FILE", "data/telemetry/pipeline_spans.jsonl")
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "span_id": uuid.uuid4().hex[:16],
            "name": name,
            "duration_ms": round(elapsed, 3),
            "success": success,
            "error_type": error,
            "attributes": {k: v for k, v in (attributes or {}).items()
                           if isinstance(v, (str, int, float, bool)) or v is None},
        }
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass



def record_stage_duration(name, duration_ms, attributes=None, success=True):
    """Persist an explicitly measured end-to-end duration to the local stage timeline."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "span_id": uuid.uuid4().hex[:16],
        "name": name,
        "duration_ms": round(float(duration_ms), 3),
        "success": bool(success),
        "error_type": None,
        "attributes": {k: v for k, v in (attributes or {}).items()
                       if isinstance(v, (str, int, float, bool)) or v is None},
    }
    path = os.getenv("PIPELINE_SPANS_FILE", "data/telemetry/pipeline_spans.jsonl")
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\\n")
    except OSError:
        pass

def record_otel_request(provider, model, duration_ms, success, input_tokens=None, output_tokens=None):
    if _METER is None:
        setup_telemetry()
    if _METER is None:
        return
    attrs = {"llm.provider": provider, "llm.model": model, "status": "ok" if success else "error"}
    try:
        _METER.create_counter("llm.requests", description="LLM inference requests").add(1, attrs)
        _METER.create_histogram("llm.request.duration", unit="ms").record(duration_ms, attrs)
        if input_tokens is not None:
            _METER.create_counter("llm.input_tokens", unit="{token}").add(int(input_tokens), attrs)
        if output_tokens is not None:
            _METER.create_counter("llm.output_tokens", unit="{token}").add(int(output_tokens), attrs)
    except Exception:
        pass
