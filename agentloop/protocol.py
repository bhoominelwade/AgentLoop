"""The action protocol — the core contract between the model and the runtime.

Each step the model returns **only** one JSON object, one of two shapes:

    {"thought": "...", "action": "tool_call", "tool": "calculator",
     "args": {"expression": "23*19"}}

    {"thought": "...", "action": "final_answer", "answer": "The result is 437."}

Prose, extra keys, or malformed-but-fenced JSON are protocol violations. A
violation is **not** a crash: :func:`parse` raises :class:`ProtocolError` whose
message is the observation the runtime feeds back so the agent can retry.
"""

from __future__ import annotations

import json
import re
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, ValidationError

# The single observation handed back on any malformed/invalid action.
RETRY_OBSERVATION = "Invalid action format. Respond with valid JSON."


class ToolCall(BaseModel):
    """A decision to call a named tool with arguments."""

    model_config = ConfigDict(extra="forbid")

    thought: str
    action: Literal["tool_call"]
    tool: str
    args: dict = {}


class FinalAnswer(BaseModel):
    """A decision to end the run with an answer."""

    model_config = ConfigDict(extra="forbid")

    thought: str
    action: Literal["final_answer"]
    answer: str


Action = Union[ToolCall, FinalAnswer]


class ProtocolError(Exception):
    """Raised on a protocol violation; ``str(err)`` is the retry observation."""

    def __init__(self, observation: str = RETRY_OBSERVATION) -> None:
        super().__init__(observation)
        self.observation = observation


_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _strip_fences(raw: str) -> str:
    """Remove a single surrounding ```...``` markdown fence if present."""
    match = _FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


def parse(raw: str) -> Action:
    """Parse a raw model response into a validated :class:`Action`.

    Strips a stray markdown fence, strict-parses JSON, then validates the shape.
    Any failure raises :class:`ProtocolError` carrying the retry observation.
    """
    text = _strip_fences(raw)

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        raise ProtocolError()

    if not isinstance(data, dict):
        raise ProtocolError()

    action = data.get("action")
    if action == "tool_call":
        model: type[BaseModel] = ToolCall
    elif action == "final_answer":
        model = FinalAnswer
    else:
        raise ProtocolError()

    try:
        return model.model_validate(data)
    except ValidationError:
        raise ProtocolError()
