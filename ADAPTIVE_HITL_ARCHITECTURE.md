# Adaptive Intelligence + Human-in-the-Loop

The review workflow is intentionally separated into three layers:

1. **Extraction confidence** — confidence produced by the extraction pipeline and source grounding.
2. **Human validation** — corrections are persisted in each JSON record and an append-only JSONL audit trail.
3. **Adaptive feedback** — `AdaptiveFeedbackLearner` stores field-level correction statistics in
   `data/adaptive_feedback/field_learning.json`, while `AdaptiveEngine.background_refresh()` refreshes
   the corrected record corpus in a daemon thread after the user saves corrections.

This is adaptive learning/feedback, not silent fine-tuning of the LLM weights. The system does not claim
that a corrected invoice has retrained Nemotron. Instead, it makes the corrected state durable, refreshes
the Adaptive Intelligence corpus, and preserves the human feedback for future adaptive policies.

## Runtime flow

```text
PDF
  -> extraction
  -> field confidence
  -> PDF + editable review
  -> human correction
  -> corrected JSON + audit trail
  -> local feedback learner
  -> background AdaptiveAI corpus refresh
  -> GraphRAG / retrieval uses corrected records
```

## Files

- `ecosystem/adaptive.py` — AdaptiveAI integration + persistent feedback learner + background refresh
- `app.py` — PDF review UI, field editing, correction audit, graph refresh, background adaptive refresh
- `extraction/invoice_extractor.py` — field-level extraction confidence
- `tests/test_review_pipeline.py` — confidence, JSON feedback, and persistent learning tests
- `pytest.ini` — makes project-local imports work under pytest
