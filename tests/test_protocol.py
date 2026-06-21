"""Slice 2 gate — the action protocol parser.

Valid shapes parse; malformed JSON / wrong shape / extra keys raise
ProtocolError carrying the retry observation; fenced JSON still parses.
"""

import json

import pytest

from agentloop.protocol import (
    RETRY_OBSERVATION,
    FinalAnswer,
    ProtocolError,
    ToolCall,
    parse,
)


def test_valid_tool_call_parses():
    raw = json.dumps(
        {
            "thought": "I should compute this.",
            "action": "tool_call",
            "tool": "calculator",
            "args": {"expression": "23*19"},
        }
    )
    action = parse(raw)
    assert isinstance(action, ToolCall)
    assert action.tool == "calculator"
    assert action.args == {"expression": "23*19"}


def test_valid_final_answer_parses():
    raw = json.dumps(
        {
            "thought": "Done.",
            "action": "final_answer",
            "answer": "The result is 437.",
        }
    )
    action = parse(raw)
    assert isinstance(action, FinalAnswer)
    assert action.answer == "The result is 437."


def test_tool_call_args_default_to_empty():
    raw = json.dumps(
        {"thought": "no args needed", "action": "tool_call", "tool": "ping"}
    )
    action = parse(raw)
    assert isinstance(action, ToolCall)
    assert action.args == {}


def test_fenced_json_still_parses():
    raw = """```json
{"thought": "fenced", "action": "final_answer", "answer": "ok"}
```"""
    action = parse(raw)
    assert isinstance(action, FinalAnswer)
    assert action.answer == "ok"


def test_bare_fence_without_lang_parses():
    raw = '```\n{"thought": "t", "action": "tool_call", "tool": "x", "args": {}}\n```'
    action = parse(raw)
    assert isinstance(action, ToolCall)


def test_malformed_json_raises_protocol_error_with_retry_observation():
    with pytest.raises(ProtocolError) as exc_info:
        parse("this is not json at all")
    assert exc_info.value.observation == RETRY_OBSERVATION
    assert str(exc_info.value) == RETRY_OBSERVATION


def test_unknown_action_rejected():
    raw = json.dumps({"thought": "t", "action": "dance"})
    with pytest.raises(ProtocolError):
        parse(raw)


def test_extra_keys_rejected():
    raw = json.dumps(
        {
            "thought": "t",
            "action": "final_answer",
            "answer": "a",
            "sneaky": True,
        }
    )
    with pytest.raises(ProtocolError):
        parse(raw)


def test_non_object_json_rejected():
    with pytest.raises(ProtocolError):
        parse("[1, 2, 3]")


def test_missing_required_field_rejected():
    # tool_call without a 'tool' field is invalid.
    raw = json.dumps({"thought": "t", "action": "tool_call", "args": {}})
    with pytest.raises(ProtocolError):
        parse(raw)
