from unittest.mock import Mock, patch


def test_adaptive_query_records_latency_even_without_token_usage(tmp_path):
    from ecosystem.adaptive import AdaptiveEngine
    engine = AdaptiveEngine.__new__(AdaptiveEngine)
    engine.engine = Mock()
    engine.model = "test-model"
    engine.engine.ask.return_value = {"answer": "hello"}

    with patch("ecosystem.adaptive.record_request") as record:
        result, error = engine.ask("question")

    assert error is None
    assert result["answer"] == "hello"
    kwargs = record.call_args.kwargs
    assert kwargs["provider"] == "ollama"
    assert kwargs["model"] == "test-model"
    assert kwargs["success"] is True
    assert kwargs["tokens_known"] is False
    assert kwargs["source"] == "adaptive_intelligence"
    assert kwargs["duration_ms"] >= 0


def test_adaptive_query_records_usage_when_available():
    from ecosystem.adaptive import AdaptiveEngine
    engine = AdaptiveEngine.__new__(AdaptiveEngine)
    engine.engine = Mock()
    engine.model = "test-model"
    engine.engine.ask.return_value = {
        "answer": "hello",
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }

    with patch("ecosystem.adaptive.record_request") as record:
        engine.ask("question")

    kwargs = record.call_args.kwargs
    assert kwargs["input_tokens"] == 11
    assert kwargs["output_tokens"] == 7
    assert kwargs["tokens_known"] is True


def test_adaptive_query_records_failures():
    from ecosystem.adaptive import AdaptiveEngine
    engine = AdaptiveEngine.__new__(AdaptiveEngine)
    engine.engine = Mock()
    engine.model = "test-model"
    engine.engine.ask.side_effect = RuntimeError("provider unavailable")

    with patch("ecosystem.adaptive.record_request") as record:
        result, error = engine.ask("question")

    assert result is None
    assert "provider unavailable" in error
    assert record.call_args.kwargs["success"] is False
