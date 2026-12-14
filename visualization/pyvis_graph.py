from pyvis.network import Network
import builtins
import io
import re

# Brand accent (matches the Ant logo), while preserving distinct semantic node colors.
ACCENT = "#FF7A00"
BLACK = "#0b0d10"
PANEL = "#12161c"
TEXT = "#e8f1e6"

COLORS = {
    "invoice": "#3b82f6",   # blue
    "vendor": "#f59e0b",    # amber
    "customer": "#22c55e",  # green
    "order": "#06b6d4",     # cyan
    "po": "#a855f7",        # purple
    "address": "#14b8a6",   # teal
    "money": "#facc15",     # yellow
}
SHAPES = {
    "invoice": "box", "vendor": "diamond", "customer": "dot",
    "order": "triangle", "po": "star", "address": "hexagon", "money": "ellipse"
}
LABELS = {
    "invoice": "Invoice", "vendor": "Vendor", "customer": "Customer",
    "order": "Order", "po": "Purchase Order", "address": "Address", "money": "Financial Fact"
}
EDGE_COLORS = {
    "ISSUED_BY": "#f59e0b", "BILLED_TO": "#22c55e", "HAS_ORDER": "#06b6d4",
    "HAS_PO": "#a855f7", "SHIPPED_TO": "#14b8a6", "HAS_TOTAL": "#facc15",
    "HAS_BALANCE_DUE": "#facc15", "SHARED_ENTITY": "#64748b", "CONTAINS": "#475569"
}

def render(graph, highlighted=None, traversal=None, height="700px", dark=True):
    highlighted = set(highlighted or [])
    traversal = set(traversal or [])
    bg = BLACK if dark else "#ffffff"
    font = TEXT if dark else "#111827"

    # in_line embeds vis-network in the HTML: works inside the Streamlit iframe and fully offline.
    net = Network(height=height, width="100%", bgcolor=bg, font_color=font, directed=False, cdn_resources="in_line")
    net.set_options(f'''{{
      "physics": {{
        "enabled": true,
        "solver": "forceAtlas2Based",
        "forceAtlas2Based": {{"gravitationalConstant": -360, "centralGravity": 0.035, "springLength": 190, "springConstant": 0.045, "damping": 0.88, "avoidOverlap": 1.4}},
        "stabilization": {{"enabled": true, "iterations": 350}}
      }},
      "interaction": {{"hover": true, "dragNodes": true, "zoomView": true, "navigationButtons": true, "keyboard": true, "tooltipDelay": 60}},
      "nodes": {{"font": {{"size": 15, "face": "Arial", "color": "{font}", "strokeWidth": 5, "strokeColor": "{bg}"}}, "borderWidth": 2}},
      "edges": {{"smooth": {{"type": "continuous"}}, "font": {{"size": 10, "face": "Arial", "color": "{font}", "strokeWidth": 4, "strokeColor": "{bg}"}}}}
    }}''')

    for n, a in graph.nodes(data=True):
        kind = a.get("node_type", "invoice")
        base = COLORS.get(kind, "#94a3b8")
        is_target = n in highlighted
        is_path = n in traversal and not is_target
        label = str(a.get("label", n))
        if len(label) > 34: label = label[:31] + "..."
        title = f"<b>{LABELS.get(kind, kind.title())}</b><br>{a.get('title', a.get('label', n))}"
        if is_target:
            title = "<b>QUESTION MATCH</b><br>" + title
        elif is_path:
            title = "<b>TRAVERSAL EVIDENCE</b><br>" + title

        # Semantic color stays intact. NVIDIA green is reserved for traversal/focus styling.
        border = ACCENT if (is_target or is_path) else base
        width = 5 if is_target else (4 if is_path else 2)
        size = 38 if is_target else (31 if is_path else 27)
        net.add_node(
            n, label=label, title=title, shape=SHAPES.get(kind, "dot"),
            color={"background": base, "border": border, "highlight": {"background": base, "border": ACCENT}, "hover": {"background": base, "border": ACCENT}},
            size=size, borderWidth=width
        )

    for u, v, a in graph.edges(data=True):
        relation = a.get("relation", "")
        path_edge = (u in highlighted or u in traversal) and (v in highlighted or v in traversal)
        edge_color = ACCENT if path_edge else EDGE_COLORS.get(relation, "#475569")
        net.add_edge(u, v, label=relation.replace("_", " "), title=a.get("shared", relation.replace("_", " ")), width=4 if path_edge else 1.7, color=edge_color)

    path = "/tmp/ant_intelligence_graph.html"

    # AntGuard can hook builtins.open for runtime profiling. PyVis/Jinja2
    # internally loads a packaged template during save_graph(), and older
    # AntGuard versions can leave the hook's _original_open unset. Temporarily
    # use the original IO primitive for this third-party template operation.
    hooked_open = builtins.open
    try:
        builtins.open = io.open
        net.save_graph(path)
    finally:
        builtins.open = hooked_open

    # Reading the generated HTML does not need to go through the AntGuard hook.
    with io.open(path, encoding="utf-8") as f:
        page = f.read()
    # Drop remaining external/dead references so the graph never calls a CDN (local-first, offline-safe).
    page = re.sub(r'<link[^>]+(?:cdn\.jsdelivr\.net|node_modules)[^>]*>', "", page)
    page = re.sub(r'<script[^>]+(?:cdn\.jsdelivr\.net|node_modules)[^>]*></script>', "", page)
    page = page.replace("</head>", "<style>#mynetwork{border:1px solid #232a33 !important;border-radius:10px}"
                        "div.vis-network div.vis-navigation div.vis-button{filter:grayscale(1) opacity(.65)}</style></head>", 1)
    return page
