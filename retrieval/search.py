import re
import networkx as nx
from rapidfuzz import fuzz

STOP = {"the","is","a","an","for","from","to","of","and","or","in","on","show","find","give","tell","what","which","who","how","many","me","all","are","with","does","do","has","have","please","can","could","invoice","invoices","balance","due","value","total","number","vendor","customer","customers","vendors","billed","bill","was","were","is","are"}

def norm(text): return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()
def tokens(text): return [t for t in re.findall(r"[a-zA-Z0-9$.,/-]+", (text or "").lower()) if t not in STOP]

def score_record(query, r):
    ql=(query or "").lower(); fields=["filename","document","document_type","invoice_number","vendor","customer","ship_to","invoice_date","due_date","purchase_order","order_id","currency","subtotal","tax","total","balance_due"]
    score=0.0
    for field in fields:
        value=str(r.get(field) or ""); v=value.lower()
        if not v: continue
        if v in ql and len(v)>2: score += 60 if field in {"invoice_number","vendor","customer"} else 25
        score += fuzz.partial_ratio(v, ql)/100*(12 if field in {"invoice_number","vendor","customer"} else 4)
    searchable=norm(" ".join(str(r.get(k) or "") for k in fields))
    for t in tokens(query):
        if t in searchable: score += 3
    return score

def search_records(records, query, top_k=12):
    q=norm(query); exact=[]
    for r in records:
        vals=[r.get("invoice_number"),r.get("vendor"),r.get("customer"),r.get("order_id"),r.get("purchase_order")]
        if any(v and len(norm(v))>=3 and norm(v) in q for v in vals): exact.append(r)
    pool=exact if exact else records
    scored=sorted(((score_record(query,r),r) for r in pool), key=lambda x:x[0], reverse=True)
    return [r for s,r in scored[:top_k] if s>0] if not exact else [r for _,r in scored[:top_k]]

def financial_focus(query):
    q=(query or "").lower(); focus=set()
    if any(x in q for x in ["balance due","amount due","outstanding","open balance","balance"]): focus.add("balance_due")
    if any(x in q for x in ["invoice value","invoice total","total amount","grand total","total value"]): focus.add("total")
    return focus

def _invoice_id(x): return f"invoice::{norm(x) or 'unknown'}"

def graph_nodes_for_records(graph, records, include_money=False, money_fields=None):
    money_fields=set(money_fields or []); nodes=set()
    for r in records:
        inv=_invoice_id(r.get("invoice_number") or r.get("document"))
        if inv not in graph: continue
        nodes.add(inv)
        for n in graph.neighbors(inv):
            kind=graph.nodes[n].get("node_type")
            if kind=="money":
                if not include_money or graph.nodes[n].get("money_field") not in money_fields: continue
            if kind in {"vendor","customer","order","po","address","money"}: nodes.add(n)
    return nodes

def query_target_nodes(graph, records, query):
    q=norm(query); targets=set()
    for r in records:
        for kind,value in [("invoice",r.get("invoice_number")),("vendor",r.get("vendor")),("customer",r.get("customer")),("order",r.get("order_id")),("po",r.get("purchase_order"))]:
            if value and len(norm(value))>=3 and norm(value) in q:
                n=f"{kind}::{norm(value)}"
                if n in graph: targets.add(n)
    return targets

def focused_neighborhood(graph,seeds,targets=None,hops=2,max_nodes=80):
    seeds=set(seeds or []); targets=set(targets or []); nodes=set()
    for seed in seeds:
        if seed in graph: nodes.update(nx.single_source_shortest_path_length(graph,seed,cutoff=hops).keys())
    nodes={n for n in nodes if graph.nodes[n].get("node_type") not in {"document","type"}}
    if targets:
        for target in targets:
            for seed in seeds:
                try:
                    path=nx.shortest_path(graph,target,seed); nodes.update(x for x in path if graph.nodes[x].get("node_type") not in {"document","type"})
                except (nx.NetworkXNoPath,nx.NodeNotFound): pass
    if len(nodes)>max_nodes:
        ranked=sorted(nodes,key=lambda n:(n in targets,n in seeds,graph.degree(n)),reverse=True); nodes=set(ranked[:max_nodes])
    return nodes

def traversal_nodes(graph,nodes,targets): return set(nodes)-set(targets or [])

def answer_context(records):
    return [{k:r.get(k) for k in ["document","document_type","invoice_number","vendor","customer","ship_to","invoice_date","due_date","purchase_order","order_id","currency","subtotal","tax","total","balance_due"]} for r in records]

def _mentions(records, q):
    qn=norm(q); selected=list(records)
    # Explicit invoice/customer/vendor mentioned in the question narrows the answer.
    mentioned=[]
    for r in records:
        vals=[r.get("invoice_number"),r.get("customer"),r.get("vendor"),r.get("order_id"),r.get("purchase_order")]
        if any(v and norm(v) in qn for v in vals): mentioned.append(r)
    return mentioned or selected

def deterministic_answer(question, records):
    if not records: return None
    q=(question or "").lower(); rs=_mentions(records,q)
    if "balance due" in q or "amount due" in q or "outstanding" in q or "open balance" in q:
        rows=[(r.get("invoice_number") or r.get("document"),r.get("balance_due")) for r in rs if r.get("balance_due") is not None]
        if rows: return "Balance due: " + "; ".join(f"Invoice {i}: ${float(v):,.2f}" for i,v in rows) + "."
    if "invoice value" in q or "invoice total" in q or "total amount" in q or "grand total" in q or "total value" in q:
        rows=[(r.get("invoice_number") or r.get("document"),r.get("total")) for r in rs if r.get("total") is not None]
        if rows: return "Invoice total: " + "; ".join(f"Invoice {i}: ${float(v):,.2f}" for i,v in rows) + "."
    if "invoice number" in q:
        vals=list(dict.fromkeys(str(r.get("invoice_number")) for r in rs if r.get("invoice_number")))
        if vals: return "Invoice number(s): " + ", ".join(vals) + "."
    if "vendor" in q and "invoice" in q:
        vals=list(dict.fromkeys(str(r.get("vendor")) for r in rs if r.get("vendor")))
        if vals: return "Vendor(s): " + ", ".join(vals) + "."
    if "which vendors" in q and "billed" in q:
        vals=list(dict.fromkeys(str(r.get("vendor")) for r in rs if r.get("vendor")))
        if vals: return "Vendor(s): " + ", ".join(vals) + "."
    return None
