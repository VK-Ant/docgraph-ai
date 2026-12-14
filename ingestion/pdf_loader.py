import pymupdf

def extract_pdf(pdf_bytes: bytes):
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for i, page in enumerate(doc):
        pages.append({
            "page": i + 1,
            "text": page.get_text("text") or ""
        })
    doc.close()
    return pages

def flatten_pages(pages):
    return "\n\n".join(
        f"[PAGE {p['page']}]\n{p['text']}"
        for p in pages
    )
