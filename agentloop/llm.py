"""The LLM client abstraction.

The agent depends only on the :class:`LLMClient` protocol — ``complete(system,
scratchpad) -> str``. :class:`AnthropicClient` is the real (Claude) implementation;
:class:`FakeClient` returns scripted outputs so the loop is deterministic and the
test suite runs offline and free.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    """Anything that can turn a system prompt + scratchpad into the next response."""

    def complete(self, system: str, scratchpad: str) -> str:  # pragma: no cover
        ...


class FakeClient:
    """Returns queued responses in order; records the prompts it was given.

    Used in every test so steps and the loop are deterministic with no network.
    If the queue empties, it repeats the last response (keeps loop tests simple).
    """

    def __init__(self, responses: list[str]) -> None:
        if not responses:
            raise ValueError("FakeClient needs at least one scripted response")
        self._responses = list(responses)
        self._i = 0
        self.calls: list[tuple[str, str]] = []  # (system, scratchpad) per call

    def complete(self, system: str, scratchpad: str) -> str:
        self.calls.append((system, scratchpad))
        if self._i < len(self._responses):
            resp = self._responses[self._i]
            self._i += 1
        else:
            resp = self._responses[-1]
        return resp


class AnthropicClient:
    """Real Claude client. Imported lazily so the core never requires the SDK."""

    def __init__(
        self,
        model: str = "claude-opus-4-8",
        api_key: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        try:
            import anthropic  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only live
            raise RuntimeError(
                "The 'anthropic' package is required for AnthropicClient. "
                "Install it with: pip install agentloop[anthropic]"
            ) from exc
        from anthropic import Anthropic

        self.model = model
        self.max_tokens = max_tokens
        self._client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, system: str, scratchpad: str) -> str:  # pragma: no cover
        message = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": scratchpad}],
        )
        # Concatenate text blocks of the response.
        return "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        )
