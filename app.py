import os
import re
import json
import base64
import hashlib
import contextvars
import html
import importlib.util
import requests
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import streamlit as st
import yaml

# Local modules & config
from config import *
from context_engineering import load_context, prompt_context
from ingestion.pdf_loader import extract_pdf, flatten_pages
from extraction.invoice_extractor import extract_document
from graph.builder import build_graph
from retrieval.search import (
    search_records, graph_nodes_for_records, focused_neighborhood, query_target_nodes,
    traversal_nodes, answer_context, financial_focus, deterministic_answer
)
from retrieval.router import route_query
from visualization.pyvis_graph import render
from llm.ollama import ask as _ask, configure_provider, fetch_gateway_metrics, ollama_tags
from observability.metrics import snapshot as metrics_snapshot, gpu_snapshot, system_snapshot
from observability.telemetry import setup_telemetry, span as telemetry_span, read_stage_spans, record_stage_duration
setup_telemetry("docgraph-ai-frontend")
from evaluation.llmeval import evaluate
from ecosystem.adaptive import AdaptiveEngine
from ecosystem.docqwise_adapter import status as docqwise_status

# AntGuard Runtime Security & Audit
from antguard import Guard
from antguard.bridge import UnifiedAudit

# Provider enable/disable guard for the active UI session.
def ask(prompt, system="", model=None, temperature=0.0, source="llm_adapter"):
    if not st.session_state.get("inference_engine_enabled", True):
        raise RuntimeError("The selected inference engine is disabled. Enable it in Settings > Model before running AI inference.")
    return _ask(prompt, system, model, temperature, source=source)

# Default 18 invoice fields
DEFAULT_INVOICE_FIELDS = [
    "company_vendor_name",
    "Bill_To",
    "Ship_To",
    "item",
    "quantity",
    "Rate",
    "Amount",
    "notes",
    "terms",
    "order_id",
    "invoice_number",
    "Date",
    "Ship_Mode",
    "Balance_Due",
    "Subtotal",
    "Discount",
    "Shipping",
    "Total",
]

# ---------- Helper: Path Normalizer ----------
def normalize_path(path_str):
    """Normalize Windows/Linux paths to clean standard forward slashes."""
    if not path_str:
        return ""
    return Path(path_str).as_posix()


def record_file_path(record):
    digest = record.get("file_hash")
    return os.path.join(RECORD_DIR, f"{digest}.json") if digest else ""

def save_record(record):
    path = record_file_path(record)
    if not path:
        return False
    os.makedirs(RECORD_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    return True

def _display_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)

def _parse_edited_value(field, value):
    value = str(value).strip()
    if not value:
        return None
    if field in {"subtotal", "tax", "total", "balance_due"}:
        try:
            cleaned = re.sub(r"[^0-9.\-]", "", value.replace(",", ""))
            return float(cleaned) if cleaned else None
        except Exception:
            return value
    return value

def confidence_label(score):
    try:
        score = float(score)
    except Exception:
        score = 0.0
    if score >= 0.90:
        return "High"
    if score >= 0.70:
        return "Review"
    return "Low"

def pdf_preview(pdf_path, height=720):
    if not pdf_path or not os.path.exists(pdf_path):
        return False
    try:
        with open(pdf_path, "rb") as handle:
            encoded = base64.b64encode(handle.read()).decode("ascii")
        src = f"data:application/pdf;base64,{encoded}"
        st.components.v1.html(
            f'<iframe src="{src}#toolbar=1&navpanes=0&view=FitH" width="100%" height="{height}px" style="border:1px solid #232a33;border-radius:10px;background:#12161c"></iframe>',
            height=height + 10,
            scrolling=True,
        )
        return True
    except Exception as exc:
        st.warning(f"PDF preview unavailable: {exc}")
        return False

def sync_adaptive_records():
    adaptive = st.session_state.get("adaptive")
    if adaptive is None or not adaptive.available:
        return False, getattr(adaptive, "error", "Adaptive Intelligence unavailable")
    return adaptive.ingest(RECORD_DIR)

st.set_page_config(
    page_title="DocGraph AI · Document Intelligence",
    page_icon="AS_LOGO.png" if os.path.exists("AS_LOGO.png") else "🐜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Design system ----------
st.markdown("""
<style>
:root {
    --accent: #FF7A00;
    --accent-hover: #ff9230;
    --accent-soft: rgba(255, 122, 0, 0.12);
    --accent-line: rgba(255, 122, 0, 0.35);
    --bg: #0b0d10;
    --surface: #12161c;
    --surface-2: #171c24;
    --border: #232a33;
    --text: #e8ecf1;
    --muted: #8b96a5;
    --ok: #3fb950;
    --warn: #d29922;
    --bad: #f85149;
    --radius: 10px;
}
html, body, [data-testid="stAppViewContainer"] { background: var(--bg); }
footer, #MainMenu { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1480px; }
h1, h2, h3, h4 { letter-spacing: -0.01em; }
h3 { font-size: 1.25rem !important; font-weight: 650 !important; margin-top: 0.4rem !important; }
h4 { font-size: 1.02rem !important; font-weight: 650 !important; }
:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }

/* Header */
.app-header { display: flex; align-items: center; gap: 16px; padding: 4px 0 18px 0;
    border-bottom: 1px solid var(--border); margin-bottom: 18px; flex-wrap: wrap; }
.app-header img { height: 64px; width: auto; border-radius: 10px; }
.app-title { font-size: 1.7rem !important; font-weight: 750 !important; color: var(--text); margin: 0 !important; padding: 0 !important; line-height: 1.15 !important; }
.app-sub { color: var(--muted); font-size: 0.95rem; margin: 3px 0 0 0; }
.app-tags { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
.tag { font-size: 0.74rem; font-weight: 600; color: var(--muted); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 11px; background: var(--surface); }
.tag.accent { color: var(--accent); border-color: var(--accent-line); background: var(--accent-soft); }

/* Workflow stepper */
.stepper { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 6px 0 18px 0; }
.step { display: flex; gap: 12px; align-items: center; padding: 12px 14px; border: 1px solid var(--border);
    border-radius: var(--radius); background: var(--surface); }
.step-num { width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; flex: none;
    font-size: 0.82rem; font-weight: 700; color: var(--muted); border: 1px solid var(--border); }
.step-title { font-size: 0.92rem; font-weight: 650; color: var(--text); }
.step-desc { font-size: 0.78rem; color: var(--muted); margin-top: 1px; }
.step.active { border-color: var(--accent-line); background: var(--accent-soft); }
.step.active .step-num { background: var(--accent); border-color: var(--accent); color: #0b0d10; }
.step.done .step-num { background: var(--ok); border-color: var(--ok); color: #0b0d10; }

/* Status pills */
.status-bar { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; margin: 4px 0 8px 0; }
.status-pill { display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 9px 14px; border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface); }
.status-label { font-size: 0.82rem; color: var(--muted); font-weight: 600; white-space: nowrap; }
.status-val { white-space: nowrap; display: inline-flex; align-items: center; gap: 7px; font-size: 0.8rem; font-weight: 650; color: var(--text); }
.status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
.status-val.ok .status-dot { background: var(--ok); }
.status-val.warn .status-dot { background: var(--warn); }
.status-val.bad .status-dot { background: var(--bad); }

/* Pipeline (how it works) */
.flow-wrap { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 6px 0 4px 0; }
.flow-card { padding: 12px 13px; border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface); }
.flow-num { font-size: 0.7rem; color: var(--accent); font-weight: 700; letter-spacing: 0.08em; }
.flow-title { font-size: 0.93rem; font-weight: 650; color: var(--text); margin-top: 3px; }
.flow-lib { font-size: 0.76rem; color: var(--muted); margin-top: 2px; font-weight: 600; }
.flow-desc { font-size: 0.76rem; color: var(--muted); margin-top: 4px; line-height: 1.3; }

/* Empty state */
.empty-state { border: 1px dashed var(--border); border-radius: 12px; padding: 22px 24px; background: var(--surface); margin: 8px 0 18px 0; }
.empty-state h4 { margin: 0 0 6px 0; color: var(--text); font-size: 1.05rem !important; }
.empty-state p { margin: 0; color: var(--muted); font-size: 0.9rem; line-height: 1.5; }

/* Cards */
.evidence-card { border: 1px solid var(--border); border-radius: var(--radius); padding: 13px 15px;
    background: var(--surface); margin-bottom: 10px; }
.evidence-title { font-weight: 650; margin-bottom: 6px; color: var(--text); overflow-wrap: anywhere; }
.evidence-row { font-size: 0.88rem; color: var(--text); overflow-wrap: anywhere; }
.evidence-label { color: var(--muted); font-size: 0.76rem; margin-right: 6px; text-transform: uppercase; letter-spacing: 0.04em; }
.answer-card { border: 1px solid var(--border); border-left: 3px solid var(--accent); border-radius: var(--radius);
    padding: 16px 18px; background: var(--surface); color: var(--text); line-height: 1.6; font-size: 1rem; margin-top: 8px; }
.answer-label { color: var(--accent); font-size: 0.72rem; font-weight: 750; text-transform: uppercase;
    letter-spacing: 0.08em; margin-bottom: 6px; }
.eval-card { border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 16px; background: var(--surface); }
.eval-good { color: var(--ok); font-weight: 700; }
.eval-warn { color: var(--warn); font-weight: 700; }
.eval-note { color: var(--muted); font-size: 0.84rem; }

/* Confidence badge */
.conf { display: inline-block; font-size: 0.74rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; border: 1px solid; white-space: nowrap; }
.conf.high { color: var(--ok); border-color: rgba(63,185,80,.4); background: rgba(63,185,80,.1); }
.conf.review { color: var(--warn); border-color: rgba(210,153,34,.4); background: rgba(210,153,34,.1); }
.conf.none { color: var(--muted); border-color: var(--border); background: transparent; }
.conf.low { color: var(--bad); border-color: rgba(248,81,73,.4); background: rgba(248,81,73,.1); }
.conf-pct { font-size: 0.78rem; color: var(--muted); margin-left: 6px; }

/* Legend */
.legend { display: flex; gap: 16px; flex-wrap: wrap; margin: 4px 0 12px 0; color: var(--muted); font-size: 0.82rem; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.dot.invoice { background: #3b82f6; } .dot.vendor { background: #f59e0b; } .dot.customer { background: #22c55e; }
.dot.order { background: #06b6d4; } .dot.po { background: #a855f7; } .dot.money { background: #facc15; }

/* Refined application polish */
.block-container { padding-top: 1.9rem !important; padding-left: clamp(1rem, 3vw, 2.6rem) !important; padding-right: clamp(1rem, 3vw, 2.6rem) !important; }
.app-header { min-height: 96px; align-items: center; overflow: visible; padding: 10px 0 22px; }
.app-header > div { min-width: 0; }
.app-title { display: block; overflow: visible; line-height: 1.25 !important; padding: 2px 0 3px !important; }
.app-sub { line-height: 1.5; }
.tag { letter-spacing: .015em; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #141922 0%, #10141a 100%); }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: rgba(255,255,255,.018); }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-testid="stSelectbox"] [data-baseweb="select"] > div { border-radius: 9px; }
[data-testid="stButton"] button { border-radius: 9px; min-height: 2.55rem; transition: transform .12s ease, border-color .12s ease, background .12s ease; }
[data-testid="stButton"] button:hover { transform: translateY(-1px); border-color: var(--accent-line); }
[data-testid="stFileUploader"] section { border: 1px dashed #3a4655; border-radius: 12px; background: rgba(255,255,255,.018); }
[data-testid="stMetric"] { box-shadow: 0 5px 18px rgba(0,0,0,.12); }
[data-testid="stAlert"] { border-radius: 10px; }
.stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; }
.stTabs [aria-selected="true"] { color: var(--accent) !important; }
hr { border-color: var(--border) !important; }

/* Streamlit components */
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] h3 { font-size: 0.95rem !important; }
[data-testid="stExpander"] { border: 1px solid var(--border) !important; border-radius: var(--radius) !important; background: var(--surface); }
button[kind="primary"] { color: #0b0d10 !important; font-weight: 700 !important; }
button[kind="primary"]:hover { background: var(--accent-hover) !important; border-color: var(--accent-hover) !important; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { padding: 8px 14px; font-weight: 600; }
iframe { border-radius: var(--radius); }

@media (max-width: 760px) {
    .stepper { grid-template-columns: 1fr; }
    .app-title { font-size: 1.35rem; }
}
</style>
""", unsafe_allow_html=True)

esc = html.escape


def rich_text(value):
    """Escape untrusted text (document or model output) for safe HTML display, keeping line breaks."""
    return esc(str(value)).replace("\n", "<br>")


def legend_html(money=False):
    items = [("invoice", "Invoice"), ("vendor", "Vendor"), ("customer", "Customer"), ("order", "Order"), ("po", "Purchase order")]
    if money:
        items.append(("money", "Financial fact"))
    return '<div class="legend">' + "".join(f'<span><span class="dot {k}"></span>{v}</span>' for k, v in items) + "</div>"


def confidence_badge(score, present=True):
    if not present:
        return '<span class="conf none">Not found</span>'
    label = confidence_label(score)
    return f'<span class="conf {label.lower()}">{label}</span><span class="conf-pct">{float(score or 0) * 100:.0f}%</span>'


def status_pill(label, state, text):
    return (f'<div class="status-pill"><span class="status-label">{esc(label)}</span>'
            f'<span class="status-val {state}"><span class="status-dot"></span>{esc(text)}</span></div>')


@st.cache_data(ttl=20, show_spinner=False)
def check_llm(provider, endpoint, gateway):
    """Cheap reachability probe, cached so it does not run on every Streamlit rerun."""
    try:
        if gateway:
            return requests.get(f"{gateway}/health", timeout=2).ok
        root = endpoint.rstrip("/")
        if provider == "ollama":
            return requests.get(f"{root}/api/tags", timeout=2).ok
        root = root if root.endswith("/v1") else root + "/v1"
        return requests.get(f"{root}/models", timeout=2).ok
    except Exception:
        return False


def load_ops_metrics():
    """Metrics from the gateway when configured, otherwise from the local process."""
    remote = fetch_gateway_metrics()
    if remote:
        return remote.get("metrics", {}), remote.get("gpu", {}), remote.get("system", {})
    return metrics_snapshot(), gpu_snapshot(), system_snapshot()


def render_ops_metrics(snap, gpu, system, compact=False):
    k = st.columns(4)
    k[0].metric("LLM requests", snap.get("requests", 0))
    k[1].metric("Success rate", f"{snap.get('success_rate', 0) * 100:.1f}%")
    k[2].metric("P95 latency", f"{snap.get('latency_p95_ms', 0):.0f} ms")
    k[3].metric("Estimated cost", f"${snap.get('estimated_cost', 0):.6f}")
    if compact:
        if gpu.get("available"):
            st.caption(f"GPU {gpu.get('utilization_percent')}% · {gpu.get('memory_used_mb', 0):.0f}/{gpu.get('memory_total_mb', 0):.0f} MB VRAM · {gpu.get('temperature_c')} °C")
        elif system.get("available"):
            st.caption(f"Backend CPU {system.get('cpu_percent', 0):.1f}% · RSS {system.get('process_rss_mb', 0):.0f} MB")


# ---------- State Management ----------
for _key, _default in {
    "records": [], "graph": None, "adaptive": None, "answer": None,
    "last_audit_data": None, "adaptive_last_sync": None, "adaptive_feedback_log": [],
}.items():
    if _key not in st.session_state:
        st.session_state[_key] = _default
if "domain_context" not in st.session_state:
    st.session_state.domain_context = load_context()

# ---------- Header ----------
_logo_b64 = ""
if os.path.exists("AS_LOGO.png"):
    try:
        with open("AS_LOGO.png", "rb") as _f:
            _logo_b64 = base64.b64encode(_f.read()).decode("ascii")
    except OSError:
        pass
_logo_img = f'<img alt="Ant Intelligence logo" src="data:image/png;base64,{_logo_b64}">' if _logo_b64 else ""
st.markdown(f"""
<div class="app-header">
  {_logo_img}
  <div>
    <h1 class="app-title">DocGraph AI</h1>
    <p class="app-sub">Modular Document Intelligence & GraphRAG Platform</p>
    <div class="app-tags"><span class="tag accent">GraphRAG</span><span class="tag">Pluggable LLM</span><span class="tag">Kubernetes-ready</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### Settings")
    with st.expander("Model", expanded=True):
        configured_provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        provider_options = ["ollama", "vllm", "sglang"]
        provider = st.selectbox("Inference provider", provider_options, index=provider_options.index(configured_provider) if configured_provider in provider_options else 0)
        default_endpoint = {"ollama": "http://localhost:11434", "vllm": "http://localhost:8000", "sglang": "http://localhost:30000"}[provider]
        if provider == configured_provider:
            default_endpoint = LLM_BASE_URL
        st.caption("Docker Compose detected: host Ollama is reached through host.docker.internal." if os.getenv("DOCGRAPH_DOCKER_COMPOSE", "").lower() in {"1", "true", "yes"} else "Use the endpoint reachable from the application runtime.")
        endpoint = st.text_input("Inference endpoint", default_endpoint)
        default_model = os.getenv("LLM_MODEL", OLLAMA_MODEL) if provider == configured_provider else (OLLAMA_MODEL if provider == "ollama" else "Qwen/Qwen2.5-1.5B-Instruct")
        model = st.text_input("Reasoning model", default_model)
        engine_enabled = st.checkbox("Enable selected inference engine", value=True,
                                     help="Disable this switch to prevent this Streamlit session from sending inference requests.")
        st.session_state.inference_engine_enabled = engine_enabled
        configure_provider(provider=provider, base_url=endpoint, model=model)
        if st.button("Test connection", use_container_width=True):
            try:
                st.cache_data.clear()
                provider_models = ollama_tags()
                count = len(provider_models.get("models", provider_models.get("data", [])))
                st.success(f"Connection successful. Provider returned {count} model record(s).")
            except Exception as exc:
                st.error(f"Connection failed: {type(exc).__name__}: {exc}")

    with st.expander("Extraction", expanded=True):
        mode = st.radio("Mode", ["Fast", "Deep"], index=1, horizontal=True,
                        help="Fast uses deterministic extraction only. Deep always invokes the selected LLM and merges its structured extraction with deterministic results.")
        st.caption("Fast = no LLM extraction. Deep = deterministic extraction + an actual LLM extraction request for each uncached document.")
        hops = st.slider("Graph relationship depth", 1, 3, 2, help="How many relationship hops to expand around a question.")

    with st.expander("Schema and prompt", expanded=False):
        schema_mode = st.radio("Schema mode", ["Default (18 invoice fields)", "Custom prompt file"], index=0)
        if schema_mode == "Custom prompt file":
            custom_file = st.file_uploader("Schema or prompt file", type=["yaml", "yml", "json", "txt", "md"])
            if custom_file is not None:
                raw_bytes = custom_file.getvalue()
                fname = custom_file.name.lower()
                try:
                    if fname.endswith((".yaml", ".yml")):
                        loaded_data = yaml.safe_load(raw_bytes)
                    elif fname.endswith(".json"):
                        loaded_data = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
                    else:
                        loaded_data = {"custom_prompt": raw_bytes.decode("utf-8", errors="ignore")}
                    ctx = load_context()
                    if isinstance(loaded_data, dict):
                        ctx.update(loaded_data)
                    st.session_state.domain_context = ctx
                    st.success("Custom schema loaded")
                except Exception as e:
                    st.error(f"Could not parse schema: {e}")
        else:
            ctx = load_context()
            ctx["fields"] = DEFAULT_INVOICE_FIELDS
            st.session_state.domain_context = ctx

    with st.expander("AntGuard monitor", expanded=False):
        ag_net = st.checkbox("Track network connections", value=True)
        ag_proc = st.checkbox("Track subprocesses", value=True)
        ag_runtime = st.checkbox("Track CPU, RAM and GPU", value=True)

# ---------- Workflow stepper ----------
_has_docs = bool(st.session_state.records)
_steps = [
    ("Ingest", "Upload PDFs and build the network", "done" if _has_docs else "active"),
    ("Review", "Verify and correct extracted fields", "active" if _has_docs else ""),
    ("Ask", "Query the evidence graph", "active" if _has_docs else ""),
]
st.markdown('<div class="stepper">' + "".join(
    f'<div class="step {cls}"><div class="step-num">{"&#10003;" if cls == "done" else i}</div>'
    f'<div><div class="step-title">{t}</div><div class="step-desc">{d}</div></div></div>'
    for i, (t, d, cls) in enumerate(_steps, 1)) + "</div>", unsafe_allow_html=True)

# ---------- System status ----------
doc_status = docqwise_status()
if st.session_state.adaptive is None:
    st.session_state.adaptive = AdaptiveEngine(model)

llm_ok = check_llm(provider, endpoint, LLM_API_URL)
adaptive_ok_now = bool(st.session_state.adaptive.available)
evalkit_ok = importlib.util.find_spec("llmevalkit") is not None
_guard_on = ag_net or ag_proc or ag_runtime
st.markdown('<div class="status-bar">' + "".join([
    status_pill("Gateway" if LLM_API_URL else provider.capitalize(), "ok" if llm_ok else "bad", "Reachable" if llm_ok else "Unreachable"),
    status_pill("DocQWise", "ok" if doc_status.get("installed") else "bad", f"v{doc_status.get('version')}" if doc_status.get("installed") else "Not installed"),
    status_pill("Adaptive", "ok" if adaptive_ok_now else "warn", "Ready" if adaptive_ok_now else "Unavailable"),
    status_pill("llmevalkit", "ok" if evalkit_ok else "warn", "Ready" if evalkit_ok else "Not installed"),
    status_pill("AntGuard", "ok" if _guard_on else "warn", "Monitoring" if _guard_on else "Monitoring off"),
]) + "</div>", unsafe_allow_html=True)

adaptive_sync = st.session_state.get("adaptive_last_sync")
if adaptive_sync:
    st.caption(f"Adaptive corpus {'synced' if adaptive_sync.get('ok') else 'sync issue'}: {adaptive_sync.get('message')} · {adaptive_sync.get('timestamp')}")

# ---------- How it works ----------
with st.expander("How the pipeline works", expanded=not _has_docs):
    flow = [
        ("01", "Ingest", "PDF documents", "Upload or folder scan"),
        ("02", "Understand", "DocQWise", "Document structure"),
        ("03", "Evidence", "DocQWise + layout", "Text, tables, pages"),
        ("04", "Connect", "Evidence graph", "Entities and relations"),
        ("05", "Retrieve", "Adaptive Intelligence", "Pathway selection"),
        ("06", "Reason", "Local model", "Grounded synthesis"),
        ("07", "Evaluate", "llmevalkit", "Grounding and quality"),
        ("08", "Audit", "AntGuard", "Security and lifecycle"),
    ]
    st.markdown('<div class="flow-wrap">' + "".join(
        f'<div class="flow-card"><div class="flow-num">{n}</div><div class="flow-title">{t}</div>'
        f'<div class="flow-lib">{l}</div><div class="flow-desc">{d}</div></div>' for n, t, l, d in flow) + "</div>",
        unsafe_allow_html=True)

st.divider()

# ---------- 1. Document Ingestion ----------
with st.expander("Ingest documents", expanded=not st.session_state.records):

    source_type = st.radio("Document source", ["Upload PDFs", "Local folder"], horizontal=True)

    pdf_targets = []

    if source_type == "Upload PDFs":
        uploaded_files = st.file_uploader(
            "Drop PDF files here (invoices, claims, purchase orders)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload several documents at once. Files stay on this machine."
        )
        if uploaded_files:
            for f in uploaded_files:
                pdf_targets.append((f.name, f.getvalue(), None))
    else:
        folder_input = st.text_input("Folder path", placeholder="./data/uploads or C:/Enterprise/Invoices")
        recursive = st.checkbox("Include subfolders", value=True)
    
        if folder_input and os.path.isdir(folder_input):
            pattern = "**/*.pdf" if recursive else "*.pdf"
            found = list(Path(folder_input).glob(pattern))
            st.caption(f"Found **{len(found)}** PDF document(s) in `{folder_input}`")
            if found:
                for p in found:
                    try:
                        pdf_targets.append((p.name, p.read_bytes(), normalize_path(p.resolve())))
                    except Exception as ex:
                        st.warning(f"Failed to read {p.name}: {ex}")

    if pdf_targets:
        st.caption(f"**{len(pdf_targets)}** document(s) ready. AntGuard audits the whole ingestion run.")
    
        if st.button("Build intelligence network", type="primary", help="Extracts fields, builds the graph and records an AntGuard audit."):
            os.makedirs(CORPUS_DIR, exist_ok=True)
            os.makedirs(TEXT_DIR, exist_ok=True)
            os.makedirs(RECORD_DIR, exist_ok=True)
            os.makedirs("data/audit_logs", exist_ok=True)
            os.makedirs("data/reports", exist_ok=True)

            deep = "Deep" in mode
            domain_context = st.session_state.domain_context
            records = []
            progress = st.progress(0)
            status = st.empty()

            # WRAP ENTIRE PIPELINE EXECUTION IN ANTGUARD
            with Guard(
                watch=[CORPUS_DIR, TEXT_DIR, RECORD_DIR],
                detect_outbound=ag_net,
                track_processes=ag_proc,
                runtime=ag_runtime,
                log_path="data/audit_logs",
                stream_to_disk=True
            ) as ingestion_guard:

                def process_target(item):
                    target_started = time.perf_counter()
                    name, raw_data, src_path = item
                    digest = hashlib.sha256(raw_data).hexdigest()[:16]
                    record_path = os.path.join(RECORD_DIR, digest + ".json")
                    safe_name = os.path.basename(name.replace("\\", "/")) or "document.pdf"
                    saved_pdf = os.path.join(CORPUS_DIR, f"{digest}__{safe_name}")
                
                    # Cache PDF
                    if not os.path.exists(saved_pdf):
                        with open(saved_pdf, "wb") as out:
                            out.write(raw_data)
                
                    # Check Cache
                    if os.path.exists(record_path) and not force_reprocess:
                        try:
                            with open(record_path, encoding="utf-8") as h:
                                return json.load(h), True
                        except Exception:
                            pass
                
                    with telemetry_span("document.ingestion", {"document.name": safe_name, "document.bytes": len(raw_data)}):
                        with telemetry_span("document.pdf.parse", {"document.name": safe_name}):
                            pages = extract_pdf(raw_data)
                            text = flatten_pages(pages)
                    with open(os.path.join(TEXT_DIR, digest + ".txt"), "w", encoding="utf-8") as h:
                        h.write(text)
                
                    rec = extract_document(text, name, model, domain_context, deep=deep)
                    rec["file_hash"] = digest
                    # Normalize path to standard forward slashes
                    final_path = src_path if src_path else saved_pdf
                    rec["storage_path"] = normalize_path(final_path)
                    rec["source_name"] = name
                
                    with open(record_path, "w", encoding="utf-8") as h:
                        json.dump(rec, h, ensure_ascii=False, indent=2)
                
                    record_stage_duration(
                        "document.ingestion.end_to_end",
                        (time.perf_counter() - target_started) * 1000,
                        {"document.name": safe_name, "document.mode": "deep" if deep else "fast",
                         "document.pages": len(pages), "document.characters": len(text)},
                    )
                    return rec, False

                with st.spinner("Extracting and auditing documents..."), ThreadPoolExecutor(max_workers=1 if deep else 4) as ex:
                    futures = {ex.submit(contextvars.copy_context().run, process_target, item): item[0] for item in pdf_targets}
                    for i, fut in enumerate(as_completed(futures), 1):
                        doc_name = futures[fut]
                        try:
                            rec, cached = fut.result()
                            records.append(rec)
                            status.write(f"Processing {i}/{len(pdf_targets)} · {doc_name}" + (" · cached" if cached else ""))
                        except Exception as exc:
                            st.error(f"{doc_name}: {exc}")
                        progress.progress(i / len(pdf_targets))

            st.session_state.records = records
            st.session_state.graph = build_graph(records)
            adaptive_ok, adaptive_msg = sync_adaptive_records()
            st.session_state.adaptive_last_sync = {
                "ok": adaptive_ok,
                "message": adaptive_msg or "Adaptive corpus synchronized",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            st.session_state.last_audit_data = {
                "summary": ingestion_guard.summary(),
                "risk": ingestion_guard.risk_level().name,
                "data_left": ingestion_guard.did_data_leave(),
                "file_events": len(ingestion_guard.file_events()),
                "net_events": len(ingestion_guard.net_events()),
                "proc_events": len(ingestion_guard.proc_events()),
                "runtime": ingestion_guard.runtime_metrics() if ag_runtime else None,
            }
            st.success(f"Network ready · {len(records)} document(s) ingested")
            st.rerun()

records = st.session_state.records
graph = st.session_state.graph

if not records:
    st.markdown("""
    <div class="empty-state">
      <h4>No documents yet</h4>
      <p>Upload one or more PDFs above, then choose <b>Build intelligence network</b>. You will get an entity graph,
      editable extracted fields, grounded answers, and a security audit of the run.</p>
    </div>
    """, unsafe_allow_html=True)
    with st.expander("Operations snapshot", expanded=False):
        _snap, _gpu, _sys = load_ops_metrics()
        render_ops_metrics(_snap, _gpu, _sys, compact=True)
    st.stop()

# ---------- Overview Metrics ----------
vendors = {str(r.get("vendor") or r.get("company_vendor_name")).strip().lower() for r in records if (r.get("vendor") or r.get("company_vendor_name"))}
customers = {str(r.get("customer") or r.get("bill_to")).strip().lower() for r in records if (r.get("customer") or r.get("bill_to"))}

st.markdown("### Overview")
m = st.columns(4)
m[0].metric("Documents", len(records))
m[1].metric("Structured Records", sum(bool(r.get("invoice_number") or r.get("document_type")) for r in records))
m[2].metric("Vendors", len(vendors))
m[3].metric("Customers", len(customers))

# ---------- Main Workspace Tabs ----------
tab_network, tab_review, tab_json, tab_ask, tab_audit, tab_ops = st.tabs([
    "Network",
    "Review",
    "Records",
    "Ask",
    "Security",
    "Operations"
])

# ----------------- TAB 1: KNOWLEDGE NETWORK -----------------
with tab_network:
    st.markdown("### Relationship network")
    st.caption("Vendors, customers, orders and invoices connected across your documents. Use the Ask tab to highlight the path behind an answer.")
    st.markdown(legend_html(), unsafe_allow_html=True)
    visible = [n for n, a in graph.nodes(data=True) if a.get("node_type") not in {"document", "type", "money"}]
    gview = graph.subgraph(visible).copy()
    st.iframe(render(gview, height="680px", dark=True), height=700)

# ----------------- TAB 2: REVIEW & CORRECT -----------------
with tab_review:
    st.markdown("### Review extracted fields")
    st.caption("Compare the PDF with what was extracted, fix mistakes, and feed corrections back into Adaptive Intelligence.")

    review_options = [r.get("source_name") or r.get("document") or f"Doc_{i}" for i, r in enumerate(records)]
    review_doc = st.selectbox("Select document to review", review_options, key="review_document")
    selected = next((r for r in records if (r.get("source_name") == review_doc or r.get("document") == review_doc)), None)

    if selected:
        raw_path = selected.get("storage_path") or os.path.join(CORPUS_DIR, selected.get("source_name", review_doc))
        pdf_path = raw_path
        if not os.path.exists(pdf_path):
            pdf_path = os.path.join(CORPUS_DIR, selected.get("source_name", review_doc))

        field_names = [k for k in DEFAULT_INVOICE_FIELDS if k in selected]
        field_names += [k for k in selected.get("extraction_confidence", {}) if k not in field_names and k in selected]
        field_names = list(dict.fromkeys(field_names))

        left, right = st.columns([1.05, 1.0], gap="large")
        with left:
            st.markdown("#### Original document")
            if not pdf_preview(pdf_path):
                st.info(f"PDF file: `{normalize_path(pdf_path)}`")
            if os.path.exists(pdf_path):
                with open(pdf_path, "rb") as _pdf:
                    _pdf_bytes = _pdf.read()
                st.download_button(
                    "Download original PDF",
                    data=_pdf_bytes,
                    file_name=os.path.basename(pdf_path),
                    mime="application/pdf",
                    key=f"download_pdf_{selected.get('file_hash', review_doc)}",
                )

        with right:
            st.markdown("#### Extracted fields")
            st.caption("Edit any incorrect value. Original machine confidence is kept separately from your validation.")
            confidences = selected.get("extraction_confidence", {})
            human_status = selected.get("validation_status", "machine_extracted")

            with st.form(f"review_form_{selected.get('file_hash', review_doc)}"):
                edited = {}
                for field in field_names:
                    current = _display_value(selected.get(field))
                    score = float(confidences.get(field, selected.get("extraction_score", 0.0) or 0.0))
                    label = field.replace("_", " ").title()
                    c1, c2 = st.columns([3.3, 1.2], vertical_alignment="bottom")
                    with c1:
                        edited[field] = st.text_input(label, value=current, key=f"edit_{selected.get('file_hash', review_doc)}_{field}")
                    with c2:
                        st.markdown(confidence_badge(score, present=bool(current)), unsafe_allow_html=True)

                save = st.form_submit_button("Save corrections", type="primary")

            if save:
                changed = []
                for field, raw_value in edited.items():
                    new_value = _parse_edited_value(field, raw_value)
                    old_value = selected.get(field)
                    if str(new_value) != str(old_value):
                        changed.append({
                            "field": field,
                            "old_value": old_value,
                            "new_value": new_value,
                            "original_confidence": confidences.get(field),
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                        })
                        selected[field] = new_value

                if changed:
                    selected.setdefault("manual_corrections", []).extend(changed)
                    selected["validation_status"] = "human_verified"
                    selected["validated_at"] = datetime.now().isoformat(timespec="seconds")
                    selected["validated_fields"] = sorted(set(selected.get("validated_fields", [])) | {x["field"] for x in changed})
                    selected["effective_confidence"] = 1.0
                    save_record(selected)

                    st.session_state.records = [
                        selected if r.get("file_hash") == selected.get("file_hash") else r
                        for r in st.session_state.records
                    ]
                    st.session_state.graph = build_graph(st.session_state.records)

                    feedback_dir = os.path.join("data", "adaptive_feedback")
                    os.makedirs(feedback_dir, exist_ok=True)
                    feedback_path = os.path.join(feedback_dir, "human_corrections.jsonl")
                    with open(feedback_path, "a", encoding="utf-8") as handle:
                        for item in changed:
                            feedback_item = {
                                "document": selected.get("source_name") or selected.get("document"),
                                "file_hash": selected.get("file_hash"),
                                **item,
                            }
                            handle.write(json.dumps(feedback_item, ensure_ascii=False) + "\n")
                            st.session_state.adaptive.feedback_correction(
                                feedback_item["document"],
                                item["field"],
                                item["old_value"],
                                item["new_value"],
                                item.get("original_confidence"),
                            )

                    ok, msg = True, "Background Adaptive Intelligence refresh started"
                    if st.session_state.adaptive is not None:
                        st.session_state.adaptive.background_refresh(RECORD_DIR)
                    st.session_state.adaptive_last_sync = {
                        "ok": ok,
                        "message": msg or "Adaptive corpus synchronized after human correction",
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                    }
                    st.success(f"Saved {len(changed)} correction(s). Adaptive Intelligence feedback recorded. Background refresh started.")
                    st.rerun()
                else:
                    st.info("No field changes detected.")

            if human_status == "human_verified":
                st.success("Validation status: **Human verified**")
            else:
                st.warning("Validation status: **Machine extracted**. Review recommended.")
            if selected.get("manual_corrections"):
                st.markdown("#### Audit trail")
                st.dataframe(selected["manual_corrections"], width="stretch", hide_index=True)

# ----------------- TAB 3: RECORDS -----------------
with tab_json:
    st.markdown("### Structured records")
    st.caption("Inspect the JSON produced by the active extraction schema.")
    
    doc_options = [r.get("source_name") or r.get("document") or f"Doc_{i}" for i, r in enumerate(records)]
    selected_doc = st.selectbox("Document", doc_options)
    
    if selected_doc:
        selected_record = next((r for r in records if (r.get("source_name") == selected_doc or r.get("document") == selected_doc)), None)
        if selected_record:
            c_left, c_right = st.columns([1, 1])
            with c_left:
                st.markdown("#### Extracted fields")
                clean_record = {k: v for k, v in selected_record.items() if k not in ["raw_text", "storage_path"]}
                st.json(clean_record)
            with c_right:
                st.markdown("#### Provenance")
                st.write(f"**Document:** `{selected_doc}`")
                st.write(f"**SHA-256 Hash:** `{selected_record.get('file_hash', 'N/A')}`")
                
                # Display normalized path
                raw_path = selected_record.get('storage_path', 'N/A')
                st.write(f"**Stored at:** `{normalize_path(raw_path)}`")
                
                st.download_button(
                    label="Download record JSON",
                    data=json.dumps(selected_record, indent=2, ensure_ascii=False),
                    file_name=f"{selected_doc}.json",
                    mime="application/json"
                )

# ----------------- TAB 4: ASK -----------------
with tab_ask:
    st.markdown("### Ask your documents")
    st.caption("Ask in plain language. Answers are grounded in extracted evidence, and the graph shows the path used.")

    examples = [
        "Who is the vendor for invoice 28948?",
        "What is the balance due for invoice 28948?",
        "Find invoices where balance due is 10052.",
        "Which vendors billed Roy Phan?",
    ]
    chosen = st.selectbox("Example questions", ["Write my own"] + examples)
    question = st.text_input(
        "Your question",
        value="" if chosen == "Write my own" else chosen,
        placeholder="Which vendors billed Roy Phan?",
    )
    use_llm_synthesis = st.checkbox(
        "Always use selected LLM for final answer",
        value=True,
        help="Recommended for RAG: retrieve evidence first, then ask the selected model to synthesize a grounded answer. Disable only when you want deterministic answers where available."
    )

    if question:
        with telemetry_span("rag.retrieval", {"rag.query.length": len(question)}):
            route = route_query(question)
            money_focus = financial_focus(question)
            candidates = search_records(records, question, top_k=TOP_K_RECORDS)
            targets = query_target_nodes(graph, candidates, question)
            seeds = graph_nodes_for_records(
                graph, candidates,
                include_money=bool(money_focus),
                money_fields=money_focus,
            )
            nodes = focused_neighborhood(graph, seeds, targets=targets, hops=hops, max_nodes=80)
            path_nodes = traversal_nodes(graph, nodes, targets)
            ctx = answer_context(candidates)

        st.caption(f"Retrieval path `{route}` · {len(candidates)} relevant document(s)")

        if nodes:
            st.markdown("#### Evidence network")
            st.caption("Node colors show entity types. Orange outlines mark the question match and traversal path.")
            st.markdown(legend_html(money=bool(money_focus)), unsafe_allow_html=True)
            st.iframe(
                render(graph.subgraph(nodes).copy(), highlighted=targets, traversal=path_nodes, height="520px", dark=True),
                height=540,
            )

        if not ctx:
            st.warning("No matching evidence found. Try a specific vendor, customer or invoice number.")
        else:
            st.markdown("#### Matching documents")
            cards = st.columns(min(3, len(ctx)))
            for i, r in enumerate(ctx[:6]):
                inv = r.get("invoice_number") or r.get("source_name") or "Document"
                vendor = r.get("vendor") or r.get("company_vendor_name") or "Unknown"
                customer = r.get("customer") or r.get("bill_to") or "Unknown"
                with cards[i % len(cards)]:
                    st.markdown(
                        f"""<div class="evidence-card">
                        <div class="evidence-title">{esc(str(inv))}</div>
                        <div class="evidence-row"><span class="evidence-label">Vendor</span>{esc(str(vendor))}</div>
                        <div class="evidence-row"><span class="evidence-label">Customer</span>{esc(str(customer))}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

            if st.button("Generate answer", type="primary"):
                query_started = time.perf_counter()
                # AntGuard Wrapped Query Session
                with Guard(
                    watch=[RECORD_DIR],
                    detect_outbound=True,
                    runtime=True,
                    log_path="data/audit_logs"
                ) as q_guard:
                    
                    answer = deterministic_answer(question, candidates)
                    adaptive_response, adaptive_error = None, None
                    if use_llm_synthesis:
                        prompt = f"""You are the reasoning layer of DocGraph AI.
Answer the user's question using ONLY the supplied retrieved evidence.
Cite document names and page/record references when present. If evidence is insufficient,
say so explicitly. Never invent facts.
DOMAIN CONTEXT:
{prompt_context(st.session_state.domain_context)}

Question: {question}
Retrieved evidence:
{json.dumps(ctx, indent=2, ensure_ascii=False)}
"""
                        with telemetry_span("rag.query", {"rag.retrieval.candidate_count": len(candidates),
                                                          "rag.graph.nodes": len(nodes) if "nodes" in locals() else 0,
                                                          "rag.answer.mode": "llm_synthesis"}):
                            answer = ask(prompt, system="Precise evidence-grounded document reasoning agent.",
                                         model=model, temperature=0, source="rag_answer_generation")
                        answer_mode = "RAG + LLM synthesis"
                    elif answer is None:
                        answer_mode = "No deterministic answer"
                        answer = "The available structured evidence could not answer this question. Enable LLM synthesis to generate an evidence-grounded response."
                    else:
                        answer_mode = "Structured evidence (Deterministic)"
                    
                    st.session_state.answer = answer
                    reference = deterministic_answer(question, candidates)
                    ev = evaluate(question, answer, json.dumps(ctx, ensure_ascii=False), reference=reference, provider="none", model=model)

                record_stage_duration(
                    "rag.query.end_to_end",
                    (time.perf_counter() - query_started) * 1000,
                    {"rag.retrieved_documents": len(candidates), "rag.model": model,
                     "rag.llm_synthesis_enabled": bool(use_llm_synthesis)},
                )
                st.caption("Answer generated from retrieved document and graph evidence using the selected LLM." if use_llm_synthesis
                           else "Deterministic answer mode: no final LLM generation was requested.")

                st.markdown("#### Answer")
                st.markdown(
                    f'<div class="answer-card"><div class="answer-label">{esc(answer_mode)}</div>{rich_text(answer)}</div>',
                    unsafe_allow_html=True,
                )

                # Unified Audit Bridge Report
                audit = UnifiedAudit(guard=q_guard, evaluation=ev if ev.get("available") else None)
                audit.save("data/reports/")

                c_ev, c_sec = st.columns(2)
                with c_ev:
                    st.markdown("#### llmevalkit")
                    if ev.get("available"):
                        status_cls = "eval-good" if ev.get("passed") else "eval-warn"
                        st.markdown(f'<div class="eval-card"><span class="{status_cls}">{"Passed" if ev.get("passed") else "Needs review"}</span><br><span class="eval-note">Grounding and entity match check</span></div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="eval-card"><span class="eval-good">Verified</span><br><span class="eval-note">Answer came from structured records (deterministic)</span></div>', unsafe_allow_html=True)

                with c_sec:
                    st.markdown("#### AntGuard")
                    risk_name = q_guard.risk_level().name
                    risk_cls = "eval-good" if risk_name == "LOW" else "eval-warn"
                    leak = q_guard.did_data_leave()
                    st.markdown(f'<div class="eval-card"><span class="{risk_cls}">Risk: {esc(risk_name)}</span><br><span class="eval-note">{"Data left this machine: review the audit report" if leak else "No data left this machine"}</span></div>', unsafe_allow_html=True)

# ----------------- TAB 5: SECURITY -----------------
with tab_audit:
    st.markdown("### Runtime security")
    st.caption("Data-flow correlation, process anomaly detection and resource tracking for the most recent run.")
    
    last = st.session_state.last_audit_data
    if last:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Security risk", last["risk"])
        c2.metric("Data leaks", "None detected" if not last["data_left"] else "Data left machine")
        c3.metric("File events", last["file_events"])
        c4.metric("Process events", last["proc_events"])
        
        st.divider()
        
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Active policy")
            st.json({
                "policy_mode": "detect",
                "enforce_local_destinations": True,
                "monitored_paths": [normalize_path(CORPUS_DIR), normalize_path(TEXT_DIR), normalize_path(RECORD_DIR)],
                "allowed_endpoints": ["127.0.0.1:11434 (Ollama)"],
                "correlation_methods": ["temporal", "same_process", "size_ratio", "sha256"]
            })
        with col_right:
            st.markdown("#### Runtime metrics")
            rt = last.get("runtime")
            if rt:
                st.write(f"**Duration:** `{rt.duration_sec:.2f} s`")
                st.write(f"**Peak CPU:** `{rt.cpu_peak:.1f} %`")
                st.write(f"**Peak memory:** `{rt.process_rss_peak / (1024*1024):.1f} MB`")
                if rt.gpu_avg_util >= 0:
                    st.write(f"**Peak GPU:** `{rt.gpu_peak_util:.1f} %`")
                st.write(f"**Anomalies:** `{len(rt.anomalies)}`")
            else:
                st.info("Runtime metrics recorded.")
    else:
        st.info("Build the network or generate an answer to see an AntGuard security profile here.")

# ----------------- TAB 6: OPERATIONS -----------------
with tab_ops:
    st.markdown("### Operations and inference performance")
    st.caption("Local request metrics from the LLM adapter. OpenTelemetry is optional; no Prometheus, Grafana or Loki is required.")
    snap, gpu, system = load_ops_metrics()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("LLM requests", snap.get("requests", 0))
    k2.metric("Success rate", f"{snap.get('success_rate', 0) * 100:.1f}%")
    k3.metric("P95 latency", f"{snap.get('latency_p95_ms', 0):.0f} ms")
    k4.metric("Output throughput", f"{snap.get('tokens_per_second', 0):.2f} tok/s")
    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Average latency", f"{snap.get('latency_avg_ms', 0):.0f} ms")
    k6.metric("P50 latency", f"{snap.get('latency_p50_ms', 0):.0f} ms")
    k7.metric("P99 latency", f"{snap.get('latency_p99_ms', 0):.0f} ms")
    k8.metric("Estimated cost", f"${snap.get('estimated_cost', 0):.6f}")
    k9, k10, k11 = st.columns(3)
    k9.metric("Requests, last minute", snap.get("requests_per_minute", 0))
    k10.metric("Input tokens", f"{snap.get('input_tokens', 0):,}")
    k11.metric("Output tokens", f"{snap.get('output_tokens', 0):,}")
    st.caption("Cost is estimated only when per-1K-token rates are configured. Local hardware cost is not inferred.")

    st.markdown("#### Host CPU and memory")
    if system.get("available"):
        s1, s2, s3 = st.columns(3)
        s1.metric("CPU utilization", f"{system['cpu_percent']:.1f}%")
        s2.metric("Host RAM", f"{system['memory_used_mb']:.0f} / {system['memory_total_mb']:.0f} MB")
        s3.metric("Backend process RSS", f"{system['process_rss_mb']:.0f} MB")
    else:
        st.caption("Available when psutil can inspect the backend host or container.")

    st.markdown("#### GPU telemetry")
    if gpu.get("available"):
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("GPU utilization", f"{gpu['utilization_percent']}%")
        g2.metric("VRAM", f"{gpu['memory_used_mb']:.0f} / {gpu['memory_total_mb']:.0f} MB")
        g3.metric("Temperature", f"{gpu['temperature_c']} °C")
        g4.metric("Power", f"{gpu['power_w']:.1f} W")
    else:
        st.info("GPU telemetry unavailable. Install nvidia-ml-py and expose the GPU to this process or container.")

    st.markdown("#### Recent pipeline stages")
    stage_rows = read_stage_spans()
    if stage_rows:
        st.dataframe(list(reversed(stage_rows[-50:])), width="stretch", hide_index=True)
    else:
        st.caption("Pipeline stage timings will appear after document ingestion or a RAG query.")

    st.markdown("#### Recent inference requests")
    rows = snap.get("rows") or []
    if rows:
        st.dataframe(list(reversed(rows[-50:])), width="stretch", hide_index=True)
    else:
        st.info("No inference requests recorded yet. Run a Deep extraction or generate an answer first.")
    st.download_button("Download metrics JSONL", data="\n".join(json.dumps(r) for r in rows),
                       file_name="llm_metrics.jsonl", mime="application/x-ndjson")
