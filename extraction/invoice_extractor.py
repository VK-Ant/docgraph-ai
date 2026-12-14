import json
import re
from llm.ollama import ask, extract_json
from context_engineering import prompt_context
from observability.telemetry import span

SCHEMA = {
    "document_type": None, "invoice_number": None, "vendor": None,
    "customer": None, "ship_to": None, "invoice_date": None,
    "due_date": None, "purchase_order": None, "order_id": None,
    "currency": None, "subtotal": None, "tax": None, "total": None,
    "balance_due": None,
}


def normalize_name(x):
    if x is None:
        return None
    x = re.sub(r"\s+", " ", str(x)).strip(" :,-")
    return x or None


def to_float(x):
    if x is None or x == "":
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = re.sub(r"[^0-9.\-]", "", str(x))
    try:
        return float(s)
    except Exception:
        return None


def _next_value_after_label(text, label):
    # Handles invoice layouts where the label and value are on adjacent lines:
    # Balance Due:\n$3,134.35
    m = re.search(rf"(?<![A-Za-z]){re.escape(label)}\s*:\s*\$?\s*([0-9][0-9,]*\.?[0-9]{{0,2}})", text, re.I)
    if m:
        return m.group(1)
    m = re.search(rf"(?<![A-Za-z]){re.escape(label)}\s*\n\s*\$?\s*([0-9][0-9,]*\.?[0-9]{{0,2}})", text, re.I)
    return m.group(1) if m else None


def deterministic(text):
    out = dict(SCHEMA)
    pats = {
        "invoice_number": [
            r"Invoice\s*(?:Number|No\.?|#)\s*[:#]?\s*([A-Za-z0-9\-/]+)",
            r"\bINVOICE\s*#\s*([A-Za-z0-9\-/]+)",
        ],
        "purchase_order": [r"(?:\bPurchase\s+Order|(?-i:\bPO\b))\s*(?:Number|No\.?|#)?\s*[:#]?\s*([A-Za-z0-9\-/]*\d[A-Za-z0-9\-/]*)"],
        "order_id": [r"Order\s*ID\s*[:#]?\s*([A-Za-z0-9\-/]+)"],
    }
    for field, patterns in pats.items():
        for pat in patterns:
            m = re.search(pat, text, re.I)
            if m:
                out[field] = normalize_name(m.group(1)); break

    # PDF text extraction can be column-oriented. In many invoice layouts the
    # balance is the first currency value and the total is the last currency value.
    # Use those layout signals before falling back to label-neighbor parsing.
    money_values = [to_float(x.replace(",", "")) for x in re.findall(r"\$\s*([0-9][0-9,]*\.?[0-9]{0,2})", text)]
    if out["balance_due"] is None and re.search(r"Balance\s+Due", text, re.I) and money_values:
        out["balance_due"] = money_values[0]
    if out["total"] is None and re.search(r"(?:^|\n)Total\s*:", text, re.I) and money_values:
        out["total"] = money_values[-1]
    for field, label in [("balance_due", "Balance Due"), ("total", "Grand Total"), ("total", "Total Amount"),
                         ("total", "Invoice Total"), ("total", "Total Due"), ("total", "Total"),
                         ("subtotal", "Subtotal"), ("tax", "Tax"), ("tax", "Sales Tax")]:
        if out[field] is None:
            out[field] = to_float(_next_value_after_label(text, label))

    # Vendor/customer labels first.
    for field, labels in {
        "vendor": ["Vendor", "Supplier", "Seller", "Merchant", "From"],
        "customer": ["Customer", "Bill To", "Buyer", "Client"],
        "ship_to": ["Ship To", "Shipping Address"],
    }.items():
        for label in labels:
            m = re.search(rf"{re.escape(label)}\s*:\s*([^\n]+)", text, re.I)
            if m:
                out[field] = normalize_name(m.group(1)); break

    # Common invoice layout: INVOICE / #123 / Vendor name / Bill To...
    # If no vendor label exists, the line immediately after the invoice number is
    # commonly the issuer/merchant. This fixes SuperStore-style invoices.
    if not out["vendor"]:
        lines = [re.sub(r"\s+", " ", x).strip() for x in text.splitlines() if x.strip()]
        for i, line in enumerate(lines):
            if re.fullmatch(r"INVOICE", line, re.I):
                for candidate in lines[i+1:i+4]:
                    if re.fullmatch(r"#?\s*\d[\w\-/]*", candidate):
                        continue
                    if not re.search(r"Bill To|Ship To|Date|Balance|Order ID|Terms|Notes|Item", candidate, re.I):
                        out["vendor"] = normalize_name(candidate); break
                if out["vendor"]: break

    m = re.search(r"(?:Invoice\s+Date|Date)\s*:\s*([A-Za-z0-9,\-/ ]{6,30})", text, re.I)
    if m: out["invoice_date"] = normalize_name(m.group(1))

    for f in ["invoice_number", "purchase_order", "order_id", "vendor", "customer", "ship_to", "invoice_date", "due_date", "currency"]:
        out[f] = normalize_name(out[f])
    for f in ["subtotal", "tax", "total", "balance_due"]:
        out[f] = to_float(out[f])
    out["document_type"] = "invoice" if re.search(r"\binvoice\b", text, re.I) else "other"
    return out


def needs_llm(r):
    return any(r.get(x) in (None, "") for x in ["invoice_number", "vendor", "customer", "balance_due", "total"])


def extract_with_nemotron(text, model, context):
    prompt = f"""Extract this business document into ONLY valid JSON using this schema:
{json.dumps(SCHEMA, indent=2)}

DOMAIN CONTEXT:
{prompt_context(context)}

DOCUMENT:
{text[:30000]}
"""
    raw = ask(prompt, system="Extract exact values. Never invent missing values. Preserve numbers exactly.",
              model=model, temperature=0, source="document_extraction")
    data = extract_json(raw)
    result = dict(SCHEMA)
    for k in result:
        if k in data: result[k] = data[k]
    for f in ["vendor","customer","ship_to","invoice_number","purchase_order","order_id","invoice_date","due_date","currency"]:
        result[f] = normalize_name(result[f])
    for f in ["subtotal","tax","total","balance_due"]:
        result[f] = to_float(result[f])
    result["document_type"] = str(result["document_type"] or "other").lower().strip()
    return result


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        if v not in (None, "", []): out[k] = v
    return out


def _value_in_source(text, value):
    if value in (None, ""):
        return False
    source = re.sub(r"\s+", " ", str(text)).strip().lower()
    value_text = re.sub(r"\s+", " ", str(value)).strip().lower()
    if not value_text:
        return False
    if value_text in source:
        return True
    # Numeric values often differ only by currency symbols/commas.
    if isinstance(value, (int, float)):
        raw = re.sub(r"[^0-9.\-]", "", value_text)
        return bool(raw) and raw in re.sub(r"[^0-9.\-]", "", source)
    return False


def field_confidences(text, deterministic_result, final_result, llm_result=None):
    """Estimate field-level extraction confidence from source grounding and method.

    This is deliberately an extraction-confidence signal, not a calibrated probability.
    Human validation is represented separately by ``validation_status``.
    """
    llm_result = llm_result or {}
    scores = {}
    for field in SCHEMA:
        value = final_result.get(field)
        if value in (None, ""):
            scores[field] = 0.0
            continue
        grounded = _value_in_source(text, value)
        was_deterministic = deterministic_result.get(field) not in (None, "")
        was_llm = llm_result.get(field) not in (None, "")
        if grounded and was_deterministic:
            score = 0.97
        elif grounded and was_llm:
            score = 0.90
        elif was_deterministic:
            score = 0.84
        elif was_llm:
            score = 0.74
        else:
            score = 0.55
        # Document type is strongly grounded by the word invoice when present.
        if field == "document_type" and re.search(r"\binvoice\b", text, re.I):
            score = max(score, 0.98)
        scores[field] = round(score, 2)
    return scores


def extract_document(text, filename, model, context, deep=True):
    with span("document.extraction", {"document.name": filename, "document.mode": "deep" if deep else "fast",
                                      "document.text.characters": len(text)}):
        with span("document.extraction.deterministic"):
            deterministic_result = deterministic(text)
        det = dict(deterministic_result)
        llm_result = {}
        source = "deterministic-fast"
        # Deep is an explicit AI-assisted extraction mode: always call the selected
        # provider, not only when deterministic fields are missing.
        if deep and text.strip():
            try:
                with span("document.extraction.llm"):
                    llm_result = extract_with_nemotron(text, model, context)
                det = merge(det, llm_result)
                source = "deterministic+llm"
            except Exception as exc:
                source = f"deterministic-fallback: {type(exc).__name__}: {exc}"
    score_fields = ["invoice_number","vendor","customer","invoice_date","total","balance_due"]
    det["filename"] = filename
    det["document"] = filename.rsplit(".", 1)[0]
    det["raw_text"] = text
    det["extraction_score"] = round(sum(det.get(f) not in (None, "") for f in score_fields) / len(score_fields), 2)
    det["extraction_confidence"] = field_confidences(text, deterministic_result, det, llm_result)
    det["validation_status"] = "machine_extracted"
    det["validated_fields"] = []
    det["manual_corrections"] = []
    det["extraction_source"] = source
    return det
