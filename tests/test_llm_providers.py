from unittest.mock import Mock, patch

from llm import ollama


def test_openai_compatible_provider_uses_chat_completions():
    ollama.configure_provider("vllm", "http://localhost:8000", "test-model")
    response = Mock()
    response.json.return_value = {"choices": [{"message": {"content": "hello"}}],
                                  "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
    response.raise_for_status.return_value = None
    with patch("llm.ollama.requests.post", return_value=response) as post:
        text, input_tokens, output_tokens = ollama._direct_generate("hi")
    assert text == "hello"
    assert input_tokens == 3 and output_tokens == 2
    assert post.call_args.args[0] == "http://localhost:8000/v1/chat/completions"


def test_ollama_provider_uses_native_generate_endpoint():
    ollama.configure_provider("ollama", "http://localhost:11434", "tiny-model")
    response = Mock()
    response.json.return_value = {"response": "hello", "prompt_eval_count": 4, "eval_count": 5}
    response.raise_for_status.return_value = None
    with patch("llm.ollama.requests.post", return_value=response) as post:
        text, input_tokens, output_tokens = ollama._direct_generate("hi")
    assert text == "hello"
    assert input_tokens == 4 and output_tokens == 5
    assert post.call_args.args[0] == "http://localhost:11434/api/generate"


def test_metrics_percentiles():
    from observability.metrics import percentile
    assert percentile([10, 20, 30, 40], .5) == 25
    assert percentile([], .95) == 0
