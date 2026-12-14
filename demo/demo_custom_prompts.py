"""
Demo: Custom Prompts & Context Engineering (v0.4.0)
====================================================
Full control over extraction prompts, system prompts, and domain context.

Requirements:
    pip install pymupdf rapidfuzz requests
    ollama pull nemotron-mini

Usage:
    python demo/demo_custom_prompts.py
    python demo/demo_custom_prompts.py --context custom_prompts/invoice_context.json
"""

import os
import sys
import json
import glob
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.pdf_loader import extract_pdf, flatten_pages
from extraction.invoice_extractor import extract_document, SCHEMA
from agent.extraction_agent import ExtractionAgent, ValidationRule
from context_engineering import load_context, prompt_context, DEFAULT_CONTEXT
from llm.ollama import ask, extract_json
from config import OLLAMA_MODEL


def banner(text):
    w = 70
    print("\n" + "=" * w)
    print(f"  {text}")
    print("=" * w)


def read_pdf(path):
    with open(path, "rb") as f:
        pages = extract_pdf(f.read())
    return flatten_pages(pages)


def demo_custom_prompt(file_path):
    """Demo 1: Your own extraction prompt."""
    banner("Demo 1: Custom Prompt")
    print("Use your own prompt to control exactly what gets extracted.")

    text = read_pdf(file_path)

    # Custom prompt with {context} placeholder
    prompt = """You are a financial document analyzer for accounts payable.
Extract the following fields from this invoice document.
Be precise with amounts -- preserve exact decimal values.
If a field is not found, return null.

Return ONLY valid JSON with these keys:
- invoice_number (string)
- vendor_name (string)
- customer_name (string)
- invoice_date (string, format: YYYY-MM-DD)
- total_amount (number)
- tax_amount (number)
- balance_due (number)
- payment_terms (string)
- line_item_count (integer)

Document:
{context}

JSON:"""

    filled = prompt.replace("{context}", text[:20000])

    raw = ask(
        filled,
        system="Financial document extraction specialist. Return only valid JSON.",
        model=OLLAMA_MODEL,
        temperature=0,
    )

    try:
        data = extract_json(raw)
        print("\nExtracted with custom prompt:")
        print(json.dumps(data, indent=2))
    except Exception as e:
        print(f"\nRaw LLM response:\n{raw[:500]}")
        print(f"JSON parse error: {e}")


def demo_prompt_template(file_path):
    """Demo 2: Prompt template with schema placeholder."""
    banner("Demo 2: Prompt Template + Schema")
    print("Template with {schema} and {context} placeholders.")

    text = read_pdf(file_path)

    schema = {
        "invoice_id": "string -- the invoice number or ID",
        "issuer": "string -- company that issued this invoice",
        "recipient": "string -- company or person being billed",
        "amount_due": "number -- the final amount to pay",
        "currency": "string -- ISO currency code (USD, EUR, etc.)",
        "status": "string -- paid, pending, or overdue",
    }

    template = """Given this extraction schema:
{schema}

Parse this business document and extract values matching each field exactly.
Do not invent values -- return null for missing fields.
Return JSON matching the schema keys.

Document:
{context}

JSON:"""

    filled = template.replace("{schema}", json.dumps(schema, indent=2))
    filled = filled.replace("{context}", text[:20000])

    raw = ask(
        filled,
        system="Precise document parser. JSON only.",
        model=OLLAMA_MODEL,
        temperature=0,
    )

    try:
        data = extract_json(raw)
        print("\nExtracted with template + schema:")
        print(json.dumps(data, indent=2))
    except Exception as e:
        print(f"\nRaw response:\n{raw[:500]}")


def demo_system_prompt(file_path):
    """Demo 3: Custom system prompt for LLM role."""
    banner("Demo 3: Custom System Prompt")
    print("Control the LLM's role and behavior with system_prompt.")

    text = read_pdf(file_path)

    # Different system prompts for different use cases
    roles = [
        {
            "name": "Accounting Assistant",
            "system": "You are an accounting assistant. Extract financial data with exact precision. Flag any suspicious amounts or inconsistencies.",
            "question": "What are the key financial figures in this invoice?",
        },
        {
            "name": "Compliance Auditor",
            "system": "You are a compliance auditor. Check this document for completeness, missing mandatory fields, and regulatory compliance issues.",
            "question": "Is this invoice compliant? What fields are missing or incomplete?",
        },
        {
            "name": "Data Entry Specialist",
            "system": "You are a data entry specialist. Extract all fields into a flat JSON structure ready for database import. Use snake_case keys.",
            "question": "Convert this invoice to a database-ready JSON record.",
        },
    ]

    for role in roles:
        print(f"\n--- Role: {role['name']} ---")
        prompt = f"""{role['question']}

Document:
{text[:15000]}
"""
        response = ask(
            prompt,
            system=role["system"],
            model=OLLAMA_MODEL,
            temperature=0,
        )
        print(f"Response:\n{response[:600]}")


def demo_domain_context(file_path, context_path=None):
    """Demo 4: Domain context file for expert-guided extraction."""
    banner("Demo 4: Domain Context (Expert Prompt)")
    print("Load a domain context JSON to guide extraction vocabulary,")
    print("field definitions, synonyms, and answer policies.")

    # Load context
    if context_path and os.path.exists(context_path):
        ctx = load_context(path=context_path)
        print(f"\nLoaded custom context from: {context_path}")
    else:
        ctx = DEFAULT_CONTEXT.copy()
        print("\nUsing default context (use --context to load custom)")

    print(f"\nDomain    : {ctx.get('domain')}")
    print(f"Doc types : {ctx.get('document_types')}")
    print(f"Fields    : {len(ctx.get('fields', []))} defined")
    print(f"Synonyms  : {len(ctx.get('synonyms', {}))} groups")

    # Show the prompt context that gets sent to LLM
    print(f"\nPrompt context (sent to LLM):")
    print(prompt_context(ctx)[:500] + "...")

    # Extract with context
    text = read_pdf(file_path)
    result = extract_document(text, file_path, OLLAMA_MODEL, ctx, deep=True)
    result.pop("raw_text", None)

    print(f"\nExtracted with domain context:")
    print(json.dumps({k: v for k, v in result.items() if k in SCHEMA}, indent=2))
    print(f"Extraction score : {result.get('extraction_score', 0):.2f}")
    print(f"Source           : {result.get('extraction_source')}")


def demo_agentic_with_context(file_path, context_path=None):
    """Demo 5: Agentic extraction with custom context."""
    banner("Demo 5: Agentic + Custom Context")
    print("Combine agentic extraction with domain-specific context.")

    # Load context
    if context_path and os.path.exists(context_path):
        ctx = load_context(path=context_path)
    else:
        ctx = DEFAULT_CONTEXT.copy()

    text = read_pdf(file_path)

    agent = ExtractionAgent(
        max_retries=2,
        cross_check=True,
        context=ctx,
        validation_rules=[
            ValidationRule("invoice_number", "required"),
            ValidationRule("vendor", "required"),
            ValidationRule("balance_due", "range", {"min": 0, "max": 1_000_000}),
        ],
    )

    result = agent.extract(text, template="invoice", filename=file_path)

    print(f"\nExtracted data:")
    print(result.to_json())
    print(f"\nConfidence : {result.confidence}")
    print(f"Strategy   : {result.strategy_used}")
    print(f"\nTrace:")
    print(result.trace.summary())


def demo_custom_context_files():
    """Demo 6: Show available custom context files."""
    banner("Demo 6: Custom Context Files")
    print("Example context files for different domains:\n")

    context_dir = "custom_prompts"
    if not os.path.isdir(context_dir):
        print(f"No {context_dir}/ directory found.")
        return

    for f in sorted(os.listdir(context_dir)):
        if f.endswith(".json"):
            path = os.path.join(context_dir, f)
            with open(path) as h:
                data = json.load(h)
            domain = data.get("domain", data.get("description", "unknown"))
            fields = len(data.get("fields", data.get("examples", [])))
            print(f"  {f}")
            print(f"    Domain : {domain}")
            print(f"    Fields : {fields}")
            print()


def main():
    parser = argparse.ArgumentParser(description="DocQWise Custom Prompts Demo")
    parser.add_argument("--file", type=str, help="PDF file to process")
    parser.add_argument("--context", type=str, help="Custom context JSON file")
    parser.add_argument("--demo", type=int, help="Run specific demo (1-6)")
    args = parser.parse_args()

    banner("DocQWise v0.4.0 -- Custom Prompts Demo")

    # Find sample file
    sample = args.file
    if not sample:
        pdfs = sorted(glob.glob("data/*.pdf"))
        if pdfs:
            sample = pdfs[0]
        else:
            print("No PDF files found. Place PDFs in data/ or use --file")
            sys.exit(1)

    print(f"Sample file: {os.path.basename(sample)}")

    demos = {
        1: lambda: demo_custom_prompt(sample),
        2: lambda: demo_prompt_template(sample),
        3: lambda: demo_system_prompt(sample),
        4: lambda: demo_domain_context(sample, args.context),
        5: lambda: demo_agentic_with_context(sample, args.context),
        6: demo_custom_context_files,
    }

    if args.demo:
        if args.demo in demos:
            demos[args.demo]()
        else:
            print(f"Demo {args.demo} not found. Available: 1-6")
    else:
        for num in sorted(demos):
            demos[num]()

    banner("Demo Complete")


if __name__ == "__main__":
    main()
