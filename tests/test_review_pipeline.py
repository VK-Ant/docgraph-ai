import json
from extraction.invoice_extractor import field_confidences


def test_field_confidence_is_source_grounded():
    text = "Invoice #INV-123\nVendor: Acme Ltd\nTotal: $125.00"
    det = {"invoice_number": "INV-123", "vendor": "Acme Ltd", "total": 125.0}
    final = dict(det)
    scores = field_confidences(text, det, final, {})
    assert scores["invoice_number"] >= 0.90
    assert scores["vendor"] >= 0.90
    assert scores["total"] >= 0.90


def test_feedback_record_is_json_serializable():
    payload = {
        "document": "invoice.pdf",
        "field": "total",
        "old_value": 100.0,
        "new_value": 125.0,
        "original_confidence": 0.62,
    }
    assert json.loads(json.dumps(payload))["new_value"] == 125.0


def test_feedback_learner_persists_field_learning(tmp_path):
    from ecosystem.adaptive import AdaptiveFeedbackLearner
    learner = AdaptiveFeedbackLearner(tmp_path / "feedback")
    learner.learn_correction("total", 0.62)
    learner.learn_observation("total")
    summary = learner.field_summary("total")
    assert summary["corrections"] == 1
    assert summary["observations"] == 1
    assert summary["correction_rate"] == 1.0
    assert (tmp_path / "feedback" / "field_learning.json").exists()
