import re
import networkx as nx
from rapidfuzz import fuzz


def canon(x):
    if not x:
        return None
    x = re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()
    return x or None


def nid(kind, value):
    return f"{kind}::{canon(value) or 'unknown'}"


def build_graph(records):
    g = nx.Graph()

    for r in records:
        doc_key = r.get("document") or r.get("filename")
        doc = f"document::{doc_key}"

        g.add_node(
            doc,
            label=doc_key,
            node_type="document",
            title=f"Document: {doc_key}",
        )

        dtype = r.get("document_type", "other")
        type_node = f"type::{dtype}"
        g.add_node(
            type_node,
            label=dtype.title(),
            node_type="type",
            title=f"Document type: {dtype}",
        )
        g.add_edge(doc, type_node, relation="CLASSIFIED_AS")

        if dtype == "invoice" and r.get("invoice_number"):
            inv = nid("invoice", r["invoice_number"])
            g.add_node(
                inv,
                label=f"Invoice {r['invoice_number']}",
                node_type="invoice",
                title=f"Invoice: {r['invoice_number']}",
            )
            g.add_edge(doc, inv, relation="CONTAINS")

            for field, kind, relation in [
                ("vendor", "vendor", "ISSUED_BY"),
                ("customer", "customer", "BILLED_TO"),
                ("ship_to", "address", "SHIPPED_TO"),
                ("order_id", "order", "HAS_ORDER"),
                ("purchase_order", "po", "HAS_PO"),
            ]:
                value = r.get(field)
                if value:
                    n = nid(kind, value)
                    g.add_node(
                        n,
                        label=str(value),
                        node_type=kind,
                        title=f"{kind.title()}: {value}",
                    )
                    g.add_edge(inv, n, relation=relation)

            # Financial facts are nodes so users can visually inspect them.
            for field, relation in [
                ("total", "HAS_TOTAL"),
                ("balance_due", "HAS_BALANCE_DUE"),
            ]:
                value = r.get(field)
                if value is not None:
                    n = f"money::{field}::{r['invoice_number']}"
                    g.add_node(
                        n,
                        label=f"{field.replace('_',' ').title()}: {value:,.2f}",
                        node_type="money",
                        money_field=field,
                        title=f"{field}: {value:,.2f}",
                    )
                    g.add_edge(inv, n, relation=relation)

    # Link invoices sharing normalized entities.
    # We do not create invoice-to-invoice edges for every weak match.
    invoices = [
        n for n, a in g.nodes(data=True)
        if a.get("node_type") == "invoice"
    ]

    for i, a in enumerate(invoices):
        for b in invoices[i+1:]:
            a_neighbors = set(g.neighbors(a))
            b_neighbors = set(g.neighbors(b))

            shared = a_neighbors & b_neighbors
            meaningful = [
                x for x in shared
                if g.nodes[x].get("node_type") in {"vendor", "customer"}
            ]

            if meaningful:
                g.add_edge(
                    a, b,
                    relation="SHARED_ENTITY",
                    shared=", ".join(
                        g.nodes[x].get("label", x)
                        for x in meaningful[:3]
                    ),
                )

    return g
