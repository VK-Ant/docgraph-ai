"""
Demo: MCP Server (v0.4.0)
=========================
Model Context Protocol server for AI agent integration.
Demonstrates how to use docqwise as a tool server for Claude, GPT, etc.

Requirements:
    pip install pymupdf rapidfuzz requests
    ollama pull nemotron-mini

Usage:
    # Demo mode (simulates MCP tool calls)
    python demo/demo_mcp.py

    # Start actual MCP server (stdio)
    python -m server.mcp_server

    # Start actual MCP server (HTTP)
    python -m server.mcp_server --port 8080
"""

import os
import sys
import json
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.mcp_server import handle_request, STATE


def banner(text):
    w = 70
    print("\n" + "=" * w)
    print(f"  {text}")
    print("=" * w)


def mcp_call(method, params=None, req_id=1):
    """Simulate an MCP JSON-RPC call and print the result."""
    request = {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
        "params": params or {},
    }
    print(f"\n>> MCP Request: {method}")
    if params:
        print(f"   Params: {json.dumps(params, indent=2)}")

    response = handle_request(request)

    if response and "error" in response:
        print(f"<< Error: {response['error']['message']}")
    elif response and "result" in response:
        result = response["result"]
        if "content" in result:
            for item in result["content"]:
                data = json.loads(item["text"])
                print(f"<< Result:")
                print(json.dumps(data, indent=2))
        elif "tools" in result:
            print(f"<< {len(result['tools'])} tools available:")
            for tool in result["tools"]:
                print(f"   - {tool['name']}: {tool['description'][:60]}...")
        else:
            print(f"<< {json.dumps(result, indent=2)}")
    return response


def main():
    banner("DocQWise v0.4.0 -- MCP Server Demo")
    print("Simulating Model Context Protocol tool calls")
    print("This is what Claude Desktop / AI agents see when using docqwise")

    # Find sample PDFs
    pdf_folder = "data"
    pdfs = sorted(glob.glob(os.path.join(pdf_folder, "*.pdf")))
    if not pdfs:
        print(f"\nNo PDFs found in {pdf_folder}/. Place invoice PDFs there first.")
        sys.exit(1)

    sample_a = pdfs[0]
    sample_b = pdfs[1] if len(pdfs) > 1 else pdfs[0]

    # ---- Step 1: Initialize ----
    banner("Step 1: MCP Initialize")
    mcp_call("initialize")

    # ---- Step 2: List tools ----
    banner("Step 2: List Available Tools")
    mcp_call("tools/list")

    # ---- Step 3: Extract (standard) ----
    banner("Step 3: Standard Extraction")
    mcp_call("tools/call", {
        "name": "docqwise_extract",
        "arguments": {"file_path": sample_a},
    })

    # ---- Step 4: Agentic extraction ----
    banner("Step 4: Agentic Extraction (multi-pass)")
    mcp_call("tools/call", {
        "name": "docqwise_extract_agentic",
        "arguments": {
            "file_path": sample_a,
            "template": "invoice",
            "max_retries": 2,
            "cross_check": True,
        },
    })

    # ---- Step 5: Classify ----
    banner("Step 5: Document Classification")
    mcp_call("tools/call", {
        "name": "docqwise_classify",
        "arguments": {"file_path": sample_a},
    })

    # ---- Step 6: Extract entities ----
    banner("Step 6: Entity Extraction")
    mcp_call("tools/call", {
        "name": "docqwise_extract_entities",
        "arguments": {"file_path": sample_a},
    })

    # ---- Step 7: PII Detection ----
    banner("Step 7: PII Detection")
    mcp_call("tools/call", {
        "name": "docqwise_detect_pii",
        "arguments": {"file_path": sample_a},
    })

    # ---- Step 8: Ingest for Q&A ----
    banner("Step 8: Ingest Documents for Q&A")
    mcp_call("tools/call", {
        "name": "docqwise_ingest",
        "arguments": {"path": pdf_folder},
    })

    # ---- Step 9: Ask a question ----
    banner("Step 9: RAG Q&A")
    mcp_call("tools/call", {
        "name": "docqwise_ask",
        "arguments": {"question": "What is the balance due for the first invoice?"},
    })

    # ---- Step 10: Semantic search ----
    banner("Step 10: Semantic Retrieval")
    mcp_call("tools/call", {
        "name": "docqwise_retrieve",
        "arguments": {"query": "invoices from SuperStore", "top_k": 3},
    })

    # ---- Step 11: Compare documents ----
    banner("Step 11: Document Comparison")
    mcp_call("tools/call", {
        "name": "docqwise_compare",
        "arguments": {
            "file_path_a": sample_a,
            "file_path_b": sample_b,
        },
    })

    # ---- Step 12: Extract tables ----
    banner("Step 12: Table Extraction")
    mcp_call("tools/call", {
        "name": "docqwise_extract_tables",
        "arguments": {"file_path": sample_a},
    })

    # ---- Claude Desktop config ----
    banner("Claude Desktop Integration")
    config = {
        "mcpServers": {
            "docqwise": {
                "command": "python",
                "args": ["-m", "docqwise.server.mcp_server"]
            }
        }
    }
    print("Add this to your claude_desktop_config.json:")
    print(json.dumps(config, indent=2))

    banner("Demo Complete")
    print(f"Total documents in server state: {len(STATE.records)}")


if __name__ == "__main__":
    main()
