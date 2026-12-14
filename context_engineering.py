import json
from pathlib import Path

DEFAULT_CONTEXT = {
    "domain": "enterprise documents",
    "document_types": ["invoice", "claim", "lot", "other"],
    "entities": ["document", "invoice", "vendor", "customer", "order", "purchase_order", "address"],
    "fields": [
        "invoice_number", "vendor", "customer", "ship_to", "invoice_date",
        "due_date", "purchase_order", "order_id", "currency", "subtotal",
        "tax", "total", "balance_due"
    ],
    "synonyms": {
        "balance_due": ["balance due", "amount due", "outstanding", "open balance"],
        "total": ["invoice total", "grand total", "total amount", "invoice value"],
        "vendor": ["vendor", "supplier", "seller", "merchant", "billed by"],
        "customer": ["customer", "buyer", "bill to", "billed to", "client"]
    },
    "answer_policy": "Answer only from retrieved evidence. If multiple records match, return all relevant records. Never invent missing values.",
    "graph_policy": "Create relationships between documents and business entities; preserve source evidence and show only question-relevant traversal in the UI.",
}


def load_context(uploaded_file=None, path=None):
    """Load a domain context pack supplied by a domain expert.

    Supported: JSON, TXT, MD. JSON is preferred because it can define ontology,
    synonyms, fields and answer/graph policies separately.
    """
    if uploaded_file is not None:
        name = getattr(uploaded_file, "name", "context.json")
        raw = uploaded_file.getvalue()
        return _parse(name, raw)
    if path:
        p = Path(path)
        if p.exists():
            return _parse(p.name, p.read_bytes())
    return DEFAULT_CONTEXT.copy()


def _parse(name, raw):
    text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
    if name.lower().endswith(".json"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                out = DEFAULT_CONTEXT.copy()
                out.update(data)
                return out
        except Exception:
            pass
    out = DEFAULT_CONTEXT.copy()
    out["expert_instructions"] = text[:12000]
    return out


def prompt_context(ctx):
    return json.dumps({
        "domain": ctx.get("domain"),
        "document_types": ctx.get("document_types"),
        "entities": ctx.get("entities"),
        "fields": ctx.get("fields"),
        "synonyms": ctx.get("synonyms"),
        "answer_policy": ctx.get("answer_policy"),
        "graph_policy": ctx.get("graph_policy"),
        "expert_instructions": ctx.get("expert_instructions", ""),
    }, ensure_ascii=False, indent=2)
