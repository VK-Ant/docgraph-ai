from extraction.invoice_extractor import deterministic, needs_llm


def test_po_regex_ignores_words_containing_po():
    r = deterministic("Invoice #9\nSupplier: Foo\nPosted by: Bob\nTotal: $50.00")
    assert r["purchase_order"] is None


def test_po_regex_still_finds_real_po():
    assert deterministic("Invoice #1\nPO Number: PO-77")["purchase_order"] == "PO-77"
    assert deterministic("Invoice #1\nPurchase Order: PO-78")["purchase_order"] == "PO-78"


def test_total_due_is_not_confused_with_subtotal():
    r = deterministic("Invoice No. 55\nSubtotal: $1,000.00\nTax: $80.00\nTotal Due: $1,080.00")
    assert r["subtotal"] == 1000.0 and r["total"] == 1080.0


def test_total_amount_label():
    assert deterministic("Invoice #2\nTotal Amount: $2,500.50")["total"] == 2500.5


def test_missing_total_triggers_llm_fallback():
    assert needs_llm({"invoice_number": "1", "vendor": "a", "customer": "b", "balance_due": 1.0, "total": None})


def test_deep_extraction_always_calls_llm_even_when_deterministic_fields_are_present(monkeypatch):
    from extraction import invoice_extractor as module

    called = []
    payload = {
        "document_type": "invoice", "invoice_number": "INV-1", "vendor": "Acme",
        "customer": "Buyer", "ship_to": None, "invoice_date": None, "due_date": None,
        "purchase_order": None, "order_id": None, "currency": "USD", "subtotal": 10,
        "tax": 1, "total": 11, "balance_due": 11,
    }

    def fake_ask(*args, **kwargs):
        called.append(kwargs.get("source"))
        return __import__("json").dumps(payload)

    monkeypatch.setattr(module, "ask", fake_ask)
    result = module.extract_document(
        "Invoice INV-1\nVendor: Acme\nCustomer: Buyer\nTotal: $11.00",
        "invoice.pdf", "test-model", {}, deep=True,
    )
    assert called == ["document_extraction"]
    assert result["extraction_source"] == "deterministic+llm"


def test_fast_extraction_does_not_call_llm(monkeypatch):
    from extraction import invoice_extractor as module

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Fast extraction must not call the LLM")

    monkeypatch.setattr(module, "ask", fail_if_called)
    result = module.extract_document("Invoice #1\nVendor: Acme", "invoice.pdf", "test-model", {}, deep=False)
    assert result["extraction_source"] == "deterministic-fast"
