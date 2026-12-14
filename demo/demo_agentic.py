"""
Demo: Agentic Extraction (v0.4.0)
=================================
Multi-pass, self-correcting extraction with validate -> retry -> cross-check loop.

Requirements:
    pip install pymupdf rapidfuzz requests
    ollama pull nemotron-mini

Usage:
    python demo/demo_agentic.py
    python demo/demo_agentic.py --file data/invoice_*.pdf
    python demo/demo_agentic.py --retries 3 --no-cross-check
"""

import os
import sys
import json
import glob
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.pdf_loader import extract_pdf, flatten_pages
from agent.extraction_agent import ExtractionAgent, ValidationRule, AgentTrace


def banner(text):
    w = 70
    print("\n" + "=" * w)
    print(f"  {text}")
    print("=" * w)


def run_single(file_path, max_retries=2, cross_check=True, verbose=True):
    """Run agentic extraction on a single file."""
    print(f"\n--- Processing: {os.path.basename(file_path)} ---")

    # Read PDF
    with open(file_path, "rb") as f:
        pages = extract_pdf(f.read())
    text = flatten_pages(pages)

    # Create agent
    agent = ExtractionAgent(
        max_retries=max_retries,
        cross_check=cross_check,
    )

    # Extract
    t0 = time.time()
    result = agent.extract(text, template="invoice", filename=file_path)
    elapsed = time.time() - t0

    # Print results
    print(f"\nExtracted data:")
    print(result.to_json())
    print(f"\nConfidence : {result.confidence}")
    print(f"Strategy   : {result.strategy_used}")
    print(f"Time       : {elapsed:.1f}s")

    if result.warnings:
        print(f"Warnings   : {len(result.warnings)}")
        for w in result.warnings:
            print(f"  - {w}")

    if verbose:
        print(f"\nAgent trace:")
        print(result.trace.summary())

    return result


def run_with_custom_rules(file_path):
    """Demo: custom validation rules."""
    print(f"\n--- Custom rules: {os.path.basename(file_path)} ---")

    with open(file_path, "rb") as f:
        pages = extract_pdf(f.read())
    text = flatten_pages(pages)

    # Define strict validation rules
    rules = [
        ValidationRule("invoice_number", "required"),
        ValidationRule("vendor", "required"),
        ValidationRule("customer", "required"),
        ValidationRule("balance_due", "required"),
        ValidationRule("balance_due", "range", {"min": 0, "max": 1_000_000}),
        ValidationRule("total", "range", {"min": 0, "max": 1_000_000}),
        ValidationRule("tax", "range", {"min": 0, "max": 500_000}),
    ]

    agent = ExtractionAgent(
        max_retries=3,
        cross_check=True,
        validation_rules=rules,
    )

    result = agent.extract(text, template="invoice", filename=file_path)

    print(f"\nExtracted data:")
    print(result.to_json())
    print(f"\nConfidence : {result.confidence}")
    print(f"\nFull trace:")
    print(result.trace.summary())

    return result


def run_with_custom_schema(file_path):
    """Demo: custom schema extraction."""
    print(f"\n--- Custom schema: {os.path.basename(file_path)} ---")

    with open(file_path, "rb") as f:
        pages = extract_pdf(f.read())
    text = flatten_pages(pages)

    # Custom schema -- just the fields you need
    custom_schema = {
        "invoice_number": None,
        "vendor": None,
        "customer": None,
        "total": None,
        "balance_due": None,
    }

    agent = ExtractionAgent(max_retries=2, cross_check=True)
    result = agent.extract(
        text,
        schema=custom_schema,
        filename=file_path,
    )

    print(f"\nExtracted (custom schema):")
    print(result.to_json())
    print(f"Confidence: {result.confidence}")

    return result


def run_batch(folder, max_retries=2, cross_check=True):
    """Demo: batch agentic extraction."""
    files = sorted(glob.glob(os.path.join(folder, "*.pdf")))
    if not files:
        print(f"No PDFs found in {folder}")
        return

    print(f"\nBatch processing {len(files)} files...")
    results = []
    t0 = time.time()

    for i, fpath in enumerate(files[:10], 1):  # cap at 10 for demo
        print(f"\n[{i}/{min(len(files), 10)}] {os.path.basename(fpath)}")
        try:
            r = run_single(fpath, max_retries=max_retries, cross_check=cross_check, verbose=False)
            results.append({
                "file": os.path.basename(fpath),
                "confidence": r.confidence,
                "warnings": len(r.warnings),
                "invoice": r.data.get("invoice_number"),
                "vendor": r.data.get("vendor"),
                "total": r.data.get("total"),
            })
        except Exception as e:
            print(f"  Error: {e}")
            results.append({"file": os.path.basename(fpath), "error": str(e)})

    elapsed = time.time() - t0

    banner("Batch Summary")
    print(f"Files processed: {len(results)}")
    print(f"Total time     : {elapsed:.1f}s")
    print(f"Avg per file   : {elapsed/len(results):.1f}s")
    print(f"\nResults:")
    for r in results:
        if "error" in r:
            print(f"  x {r['file']}: ERROR - {r['error']}")
        else:
            print(f"  + {r['file']}: conf={r['confidence']:.2f} inv={r['invoice']} vendor={r['vendor']} total={r['total']}")


def main():
    parser = argparse.ArgumentParser(description="DocQWise Agentic Extraction Demo")
    parser.add_argument("--file", type=str, help="Single PDF file to process")
    parser.add_argument("--folder", type=str, default="data", help="Folder for batch processing")
    parser.add_argument("--retries", type=int, default=2, help="Max retries for failed fields")
    parser.add_argument("--no-cross-check", action="store_true", help="Disable cross-check step")
    parser.add_argument("--batch", action="store_true", help="Run batch processing")
    parser.add_argument("--custom-rules", action="store_true", help="Demo custom validation rules")
    parser.add_argument("--custom-schema", action="store_true", help="Demo custom schema")
    args = parser.parse_args()

    banner("DocQWise v0.4.0 -- Agentic Extraction Demo")
    print("Multi-pass, self-correcting extraction pipeline")
    print("Flow: extract -> validate -> retry -> cross-check -> merge")

    # Find a sample file
    sample = args.file
    if not sample:
        pdfs = sorted(glob.glob(os.path.join(args.folder, "*.pdf")))
        if pdfs:
            sample = pdfs[0]
        else:
            print("\nNo PDF files found. Place PDFs in data/ or use --file")
            sys.exit(1)

    cross_check = not args.no_cross_check

    if args.batch:
        run_batch(args.folder, max_retries=args.retries, cross_check=cross_check)
    elif args.custom_rules:
        run_with_custom_rules(sample)
    elif args.custom_schema:
        run_with_custom_schema(sample)
    else:
        # Run all three demos on the sample file
        banner("1. Standard Agentic Extraction")
        run_single(sample, max_retries=args.retries, cross_check=cross_check)

        banner("2. Custom Validation Rules")
        run_with_custom_rules(sample)

        banner("3. Custom Schema (minimal fields)")
        run_with_custom_schema(sample)

    banner("Demo Complete")


if __name__ == "__main__":
    main()
