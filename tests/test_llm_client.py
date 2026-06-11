from types import SimpleNamespace

from avva.llm.client import OpenAIClient, _available_completion_tokens_from_error


def _chunk(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
    )


def test_parses_vllm_context_budget_error():
    error = ValueError(
        "'max_tokens' or 'max_completion_tokens' is too large: 2048. "
        "This model's maximum context length is 4096 tokens and your request "
        "has 3063 input tokens (2048 > 4096 - 3063)."
    )

    assert _available_completion_tokens_from_error(error) == 1033


def test_retries_with_available_completion_budget_on_vllm_error():
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs["max_tokens"])
            if len(calls) == 1:
                raise ValueError(
                    "'max_tokens' or 'max_completion_tokens' is too large: 2048. "
                    "This model's maximum context length is 4096 tokens and your "
                    "request has 3063 input tokens (2048 > 4096 - 3063)."
                )
            return [_chunk("ok")]

    client = OpenAIClient(
        base_url="http://localhost:8000/v1",
        api_key="EMPTY",
        model="test-model",
        max_tokens=2048,
    )
    client._client = SimpleNamespace(  # noqa: SLF001
        chat=SimpleNamespace(completions=FakeCompletions())
    )

    text, _ttft = client.complete([{"role": "user", "content": "hello"}])

    assert text == "ok"
    assert calls == [2048, 1033]
