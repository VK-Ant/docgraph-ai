def status():
    try:
        import docqwise
        return {
            "installed": True,
            "version": getattr(docqwise, "__version__", "unknown"),
        }
    except Exception as exc:
        return {
            "installed": False,
            "version": None,
            "error": str(exc),
        }


def extraction_hook():
    """
    DocQWise integration boundary.

    We intentionally do not invent undocumented API calls.
    When your installed DocQWise version's documented extraction
    function is known, connect it here.

    The rest of the application accepts:
        text
        pages
        document metadata
    so the integration is isolated.
    """
    return None
