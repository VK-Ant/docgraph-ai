def route_query(q):
    x = q.lower()

    if any(k in x for k in [
        "relationship", "related", "connected", "between",
        "across", "multiple vendors", "same vendor",
        "same customer", "associated"
    ]):
        return "graph"

    if any(k in x for k in [
        "total", "sum", "count", "how many", "highest",
        "lowest", "above", "below", "more than", "less than",
        "compare", "all"
    ]):
        return "graph"

    return "hybrid"
