"""
DocQWise MCP Server -- Model Context Protocol server for AI agent integration.

Transports:
    stdio  (default) -- JSON-RPC over stdin/stdout
    http   (--port)  -- JSON-RPC over HTTP

Tools exposed:
    docqwise_extract           -- Extract fields from a document
    docqwise_extract_agentic   -- Multi-pass self-correcting extraction
    docqwise_ask               -- RAG-powered Q&A over documents
    docqwise_ingest            -- Ingest documents into the pipeline
    docqwise_classify          -- Zero-shot document classification
    docqwise_extract_tables    -- Extract tables as structured data
    docqwise_extract_entities  -- Extract named entities
    docqwise_compare           -- Compare two documents
    docqwise_detect_pii        -- Detect PII in documents
    docqwise_retrieve          -- Semantic search across corpus

Usage:
    python -m server.mcp_server              # stdio
    python -m server.mcp_server --port 8080  # HTTP
"""

import json
import sys
import os
import argparse
import re
from typing import Any, Dict, List, Optional

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.pdf_loader import extract_pdf, flatten_pages
from extraction.invoice_extractor import extract_document, deterministic, SCHEMA
from agent.extraction_agent import ExtractionAgent, ValidationRule
from context_engineering import DEFAULT_CONTEXT, load_context, prompt_context
from llm.ollama import ask, extract_json
from graph.builder import build_graph
from retrieval.search import search_records
from config import OLLAMA_MODEL


# ---------------------------------------------------------------------------
# MCP Protocol constants
# ---------------------------------------------------------------------------

MCP_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "docqwise_extract",
        "description": "Extract structured fields from a document. Supports invoice, contract, resume, receipt templates or custom schemas.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document file (PDF, image, etc.)"},
                "template": {"type": "string", "description": "Extraction template: invoice, contract, resume, receipt", "default": "invoice"},
                "schema": {"type": "object", "description": "Custom extraction schema (overrides template)"},
                "model": {"type": "string", "description": "LLM model to use", "default": OLLAMA_MODEL},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "docqwise_extract_agentic",
        "description": "Multi-pass, self-correcting extraction with validate-retry-cross_check loop. Higher accuracy than single-pass extraction.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document file"},
                "template": {"type": "string", "description": "Extraction template", "default": "invoice"},
                "max_retries": {"type": "integer", "description": "Max retry attempts for failed fields", "default": 2},
                "cross_check": {"type": "boolean", "description": "Enable cross-check verification", "default": True},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "docqwise_ask",
        "description": "Ask a natural language question about ingested documents. Uses RAG pipeline with graph-enhanced retrieval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Natural language question"},
                "source": {"type": "string", "description": "Optional source file to scope the answer"},
                "system_prompt": {"type": "string", "description": "Custom system prompt for the LLM"},
            },
            "required": ["question"],
        },
    },
    {
        "name": "docqwise_ingest",
        "description": "Ingest a document or directory into the pipeline for Q&A and retrieval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to file or directory to ingest"},
                "model": {"type": "string", "description": "LLM model", "default": OLLAMA_MODEL},
            },
            "required": ["path"],
        },
    },
    {
        "name": "docqwise_classify",
        "description": "Zero-shot document classification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document"},
                "categories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Categories to classify into",
                    "default": ["invoice", "contract", "receipt", "report", "letter", "other"],
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "docqwise_extract_tables",
        "description": "Extract tables from a document as structured data.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "docqwise_extract_entities",
        "description": "Extract named entities (people, organizations, dates, amounts) from a document.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "docqwise_compare",
        "description": "Compare two documents and highlight differences.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path_a": {"type": "string", "description": "Path to first document"},
                "file_path_b": {"type": "string", "description": "Path to second document"},
            },
            "required": ["file_path_a", "file_path_b"],
        },
    },
    {
        "name": "docqwise_detect_pii",
        "description": "Detect personally identifiable information in a document.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "docqwise_retrieve",
        "description": "Semantic search across ingested documents.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "top_k": {"type": "integer", "description": "Number of results", "default": 5},
            },
            "required": ["query"],
        },
    },
]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class ServerState:
    def __init__(self):
        self.records: List[Dict] = []
        self.graph = None
        self.context = DEFAULT_CONTEXT.copy()
        self.model = OLLAMA_MODEL


STATE = ServerState()


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

def _read_pdf(path: str) -> str:
    with open(path, "rb") as f:
        pages = extract_pdf(f.read())
    return flatten_pages(pages)


def handle_extract(args: Dict) -> Dict:
    text = _read_pdf(args["file_path"])
    model = args.get("model", STATE.model)
    result = extract_document(text, args["file_path"], model, STATE.context, deep=True)
    # Remove raw_text from output
    result.pop("raw_text", None)
    return {"status": "ok", "extraction": result}


def handle_extract_agentic(args: Dict) -> Dict:
    text = _read_pdf(args["file_path"])
    agent = ExtractionAgent(
        model=STATE.model,
        max_retries=args.get("max_retries", 2),
        cross_check=args.get("cross_check", True),
    )
    result = agent.extract(
        text,
        template=args.get("template", "invoice"),
        filename=args["file_path"],
    )
    return {
        "status": "ok",
        "extraction": result.data,
        "confidence": result.confidence,
        "strategy": result.strategy_used,
        "warnings": result.warnings,
        "trace": result.trace.summary(),
    }


def handle_ask(args: Dict) -> Dict:
    if not STATE.records:
        return {"status": "error", "message": "No documents ingested. Use docqwise_ingest first."}

    question = args["question"]
    candidates = search_records(STATE.records, question, top_k=8)
    if not candidates:
        return {"status": "ok", "answer": "No matching evidence found.", "sources": []}

    from retrieval.search import answer_context, deterministic_answer
    ctx = answer_context(candidates)

    answer = deterministic_answer(question, candidates)
    method = "structured"
    if answer is None:
        system = args.get("system_prompt", "Precise, concise, grounded business-document analyst.")
        prompt = f"""Answer only from the supplied evidence. Never invent data.

Question: {question}
Evidence:
{json.dumps(ctx, indent=2, ensure_ascii=False)}
"""
        answer = ask(prompt, system=system, model=STATE.model, temperature=0)
        method = "llm"

    return {
        "status": "ok",
        "answer": answer,
        "method": method,
        "sources": [c.get("document", c.get("filename", "")) for c in candidates[:5]],
    }


def handle_ingest(args: Dict) -> Dict:
    path = args["path"]
    model = args.get("model", STATE.model)

    files = []
    if os.path.isdir(path):
        for f in os.listdir(path):
            if f.lower().endswith(".pdf"):
                files.append(os.path.join(path, f))
    elif os.path.isfile(path):
        files.append(path)
    else:
        return {"status": "error", "message": f"Path not found: {path}"}

    for fpath in files:
        text = _read_pdf(fpath)
        rec = extract_document(text, os.path.basename(fpath), model, STATE.context, deep=True)
        rec.pop("raw_text", None)
        STATE.records.append(rec)

    STATE.graph = build_graph(STATE.records)
    return {"status": "ok", "ingested": len(files), "total_documents": len(STATE.records)}


def handle_classify(args: Dict) -> Dict:
    text = _read_pdf(args["file_path"])
    categories = args.get("categories", ["invoice", "contract", "receipt", "report", "letter", "other"])
    prompt = f"""Classify this document into exactly one of these categories: {', '.join(categories)}
Return JSON: {{"category": "<chosen>", "confidence": <0.0-1.0>}}

DOCUMENT:
{text[:15000]}
"""
    raw = ask(prompt, system="Document classifier. Return only JSON.", model=STATE.model, temperature=0)
    try:
        data = extract_json(raw)
        return {"status": "ok", "classification": data}
    except Exception:
        return {"status": "ok", "classification": {"category": "other", "confidence": 0.0}}


def handle_extract_tables(args: Dict) -> Dict:
    text = _read_pdf(args["file_path"])
    prompt = f"""Extract all tables from this document as JSON arrays.
Return JSON: {{"tables": [{{"headers": [...], "rows": [[...], ...]}}]}}

DOCUMENT:
{text[:20000]}
"""
    raw = ask(prompt, system="Table extraction agent. Return only JSON.", model=STATE.model, temperature=0)
    try:
        data = extract_json(raw)
        return {"status": "ok", "tables": data.get("tables", [])}
    except Exception:
        return {"status": "ok", "tables": []}


def handle_extract_entities(args: Dict) -> Dict:
    text = _read_pdf(args["file_path"])
    prompt = f"""Extract all named entities from this document.
Return JSON: {{"entities": [{{"text": "...", "type": "PERSON|ORG|DATE|MONEY|LOCATION|OTHER"}}]}}

DOCUMENT:
{text[:20000]}
"""
    raw = ask(prompt, system="Named entity extraction agent. Return only JSON.", model=STATE.model, temperature=0)
    try:
        data = extract_json(raw)
        return {"status": "ok", "entities": data.get("entities", [])}
    except Exception:
        return {"status": "ok", "entities": []}


def handle_compare(args: Dict) -> Dict:
    text_a = _read_pdf(args["file_path_a"])
    text_b = _read_pdf(args["file_path_b"])
    prompt = f"""Compare these two documents. Identify key differences in fields, amounts, dates, and parties.
Return JSON: {{"differences": [{{"field": "...", "doc_a": "...", "doc_b": "..."}}], "summary": "..."}}

DOCUMENT A:
{text_a[:12000]}

DOCUMENT B:
{text_b[:12000]}
"""
    raw = ask(prompt, system="Document comparison agent. Return only JSON.", model=STATE.model, temperature=0)
    try:
        data = extract_json(raw)
        return {"status": "ok", "comparison": data}
    except Exception:
        return {"status": "ok", "comparison": {"differences": [], "summary": "Comparison failed"}}


def handle_detect_pii(args: Dict) -> Dict:
    text = _read_pdf(args["file_path"])
    # Deterministic PII detection
    patterns = {
        "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "credit_card": r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
    }
    found = []
    for pii_type, pattern in patterns.items():
        matches = re.findall(pattern, text)
        for m in matches:
            found.append({"type": pii_type, "value": m[:4] + "***", "count": 1})

    return {"status": "ok", "pii_detected": found, "has_pii": len(found) > 0}


def handle_retrieve(args: Dict) -> Dict:
    if not STATE.records:
        return {"status": "error", "message": "No documents ingested."}
    query = args["query"]
    top_k = args.get("top_k", 5)
    candidates = search_records(STATE.records, query, top_k=top_k)
    results = []
    for r in candidates:
        results.append({
            "document": r.get("document", r.get("filename", "")),
            "invoice_number": r.get("invoice_number"),
            "vendor": r.get("vendor"),
            "customer": r.get("customer"),
        })
    return {"status": "ok", "results": results}


TOOL_HANDLERS = {
    "docqwise_extract": handle_extract,
    "docqwise_extract_agentic": handle_extract_agentic,
    "docqwise_ask": handle_ask,
    "docqwise_ingest": handle_ingest,
    "docqwise_classify": handle_classify,
    "docqwise_extract_tables": handle_extract_tables,
    "docqwise_extract_entities": handle_extract_entities,
    "docqwise_compare": handle_compare,
    "docqwise_detect_pii": handle_detect_pii,
    "docqwise_retrieve": handle_retrieve,
}


# ---------------------------------------------------------------------------
# JSON-RPC / MCP protocol
# ---------------------------------------------------------------------------

def make_response(id_val, result):
    return {"jsonrpc": "2.0", "id": id_val, "result": result}


def make_error(id_val, code, message):
    return {"jsonrpc": "2.0", "id": id_val, "error": {"code": code, "message": message}}


def handle_request(request: Dict) -> Optional[Dict]:
    method = request.get("method", "")
    id_val = request.get("id")
    params = request.get("params", {})

    if method == "initialize":
        return make_response(id_val, {
            "protocolVersion": MCP_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "docqwise", "version": "0.4.0"},
        })

    if method == "notifications/initialized":
        return None  # notification, no response

    if method == "tools/list":
        return make_response(id_val, {"tools": TOOLS})

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments", {})

        handler = TOOL_HANDLERS.get(tool_name)
        if not handler:
            return make_error(id_val, -32601, f"Unknown tool: {tool_name}")

        try:
            result = handler(tool_args)
            return make_response(id_val, {
                "content": [{"type": "text", "text": json.dumps(result, indent=2, ensure_ascii=False)}],
            })
        except Exception as exc:
            return make_response(id_val, {
                "content": [{"type": "text", "text": json.dumps({"status": "error", "message": str(exc)})}],
                "isError": True,
            })

    if method == "ping":
        return make_response(id_val, {})

    return make_error(id_val, -32601, f"Method not found: {method}")


# ---------------------------------------------------------------------------
# Transport: stdio
# ---------------------------------------------------------------------------

def run_stdio():
    """JSON-RPC over stdin/stdout (MCP stdio transport)."""
    print(json.dumps({
        "jsonrpc": "2.0",
        "method": "server/hello",
        "params": {"serverInfo": {"name": "docqwise", "version": "0.4.0"}},
    }), flush=True, file=sys.stderr)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            resp = make_error(None, -32700, "Parse error")
            print(json.dumps(resp), flush=True)
            continue

        response = handle_request(request)
        if response is not None:
            print(json.dumps(response), flush=True)


# ---------------------------------------------------------------------------
# Transport: HTTP
# ---------------------------------------------------------------------------

def run_http(port: int):
    """JSON-RPC over HTTP."""
    try:
        from http.server import HTTPServer, BaseHTTPRequestHandler
    except ImportError:
        print("http.server not available", file=sys.stderr)
        sys.exit(1)

    class MCPHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                request = json.loads(body)
            except json.JSONDecodeError:
                self._send(make_error(None, -32700, "Parse error"))
                return

            response = handle_request(request)
            if response is not None:
                self._send(response)
            else:
                self._send(make_response(None, {}))

        def _send(self, data):
            payload = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            print(f"[MCP] {fmt % args}", file=sys.stderr)

    server = HTTPServer(("0.0.0.0", port), MCPHandler)
    print(f"DocQWise MCP server running on http://0.0.0.0:{port}", file=sys.stderr)
    server.serve_forever()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="DocQWise MCP Server")
    parser.add_argument("--port", type=int, default=None, help="HTTP port (omit for stdio)")
    args = parser.parse_args()

    if args.port:
        run_http(args.port)
    else:
        run_stdio()


if __name__ == "__main__":
    main()
