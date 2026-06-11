"""
OpenAI-compatible LLM client for AVVA.

Implements the LLMClient protocol defined in avva/agent/nodes.py.
All configuration is read from environment variables so switching from
OpenAI (dev) to vLLM on a GCP VM (prod) requires only changing .env —
no code changes.

The client always streams completions so it can measure TTFT (Time to
First Token), which is the primary latency metric for the prefix caching
experiment.
"""

import os
import re
import time

from openai import OpenAI

_VLLM_CONTEXT_BUDGET_RE = re.compile(
    r"(?P<requested>\d+)\s*>\s*(?P<context>\d+)\s*-\s*(?P<input>\d+)"
)


def _available_completion_tokens_from_error(error: Exception) -> int | None:
    """
    Parse vLLM's context-budget error.

    Example:
      max_tokens is too large: 2048 ... request has 3063 input tokens
      (2048 > 4096 - 3063)
    """
    match = _VLLM_CONTEXT_BUDGET_RE.search(str(error))
    if not match:
        return None

    context_tokens = int(match.group("context"))
    input_tokens = int(match.group("input"))
    return max(context_tokens - input_tokens, 0)


class OpenAIClient:
    """
    Thin wrapper around the OpenAI SDK that captures TTFT via streaming.

    Satisfies the LLMClient protocol:
        def complete(self, messages: list[dict]) -> tuple[str, float]
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv("AVVA_API_KEY", "EMPTY")
        # vLLM does not validate the API key, but the openai SDK requires
        # the field to be a non-empty string.
        if not resolved_key:
            resolved_key = "EMPTY"

        self.model = model or os.getenv("AVVA_MODEL", "gpt-4o")
        self.timeout_s = timeout_s or float(os.getenv("AVVA_LLM_TIMEOUT", "120"))
        self.max_tokens = max_tokens or int(os.getenv("AVVA_MAX_TOKENS", "2048"))
        self.temperature = (
            temperature
            if temperature is not None
            else float(os.getenv("AVVA_TEMPERATURE", "0"))
        )
        self._client = OpenAI(
            base_url=base_url or os.getenv("AVVA_BASE_URL") or None,
            api_key=resolved_key,
            timeout=self.timeout_s,
        )

    @classmethod
    def from_env(cls) -> "OpenAIClient":
        """Create a client from environment variables (standard usage)."""
        return cls()

    def complete(self, messages: list[dict]) -> tuple[str, float]:
        """
        Call the LLM and stream the response, returning (text, ttft_seconds).

        TTFT is measured as the wall-clock time from request start to the
        arrival of the first non-empty content chunk. This is the metric
        we compare with and without vLLM prefix caching.
        """
        return self._complete_with_max_tokens(messages, self.max_tokens)

    def _complete_with_max_tokens(
        self,
        messages: list[dict],
        max_tokens: int,
        retry_on_context_error: bool = True,
    ) -> tuple[str, float]:
        t_start = time.monotonic()
        ttft_s: float | None = None
        chunks: list[str] = []

        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                max_tokens=max_tokens,
                temperature=self.temperature,
                timeout=self.timeout_s,
            )
        except Exception as exc:
            available_tokens = _available_completion_tokens_from_error(exc)
            if (
                retry_on_context_error
                and available_tokens is not None
                and 0 < available_tokens < max_tokens
            ):
                return self._complete_with_max_tokens(
                    messages,
                    available_tokens,
                    retry_on_context_error=False,
                )
            raise

        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                if ttft_s is None:
                    ttft_s = time.monotonic() - t_start
                chunks.append(delta)

        return "".join(chunks), ttft_s or 0.0
