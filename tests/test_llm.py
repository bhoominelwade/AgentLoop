"""Slice 4 gate — the LLM client + prompt assembly.

FakeClient returns scripted outputs in order; the assembled prompt includes the
tool descriptions + schemas and the scratchpad.
"""

from types import SimpleNamespace

from agentloop.llm import FakeClient, LLMClient
from agentloop.prompt import build_system_prompt, render_scratchpad
from agentloop.registry import Registry


def make_registry() -> Registry:
    reg = Registry()

    @reg.tool(name="calculator", description="Evaluate an arithmetic expression.")
    def calculator(expression: str) -> str:
        return str(eval(expression))  # noqa: S307 - test stub only

    return reg


def test_fake_client_satisfies_protocol():
    assert isinstance(FakeClient(["x"]), LLMClient)


def test_fake_client_returns_queued_responses_in_order():
    client = FakeClient(["one", "two", "three"])
    assert client.complete("sys", "pad") == "one"
    assert client.complete("sys", "pad") == "two"
    assert client.complete("sys", "pad") == "three"


def test_fake_client_records_calls():
    client = FakeClient(["only"])
    client.complete("the-system", "the-scratchpad")
    assert client.calls == [("the-system", "the-scratchpad")]


def test_fake_client_repeats_last_when_exhausted():
    client = FakeClient(["a"])
    assert client.complete("s", "p") == "a"
    assert client.complete("s", "p") == "a"  # queue empty -> repeats last


def test_system_prompt_includes_tool_name_description_and_schema():
    reg = make_registry()
    prompt = build_system_prompt(reg, goal="What is 23 * 19?")
    assert "calculator" in prompt
    assert "Evaluate an arithmetic expression." in prompt
    assert "expression" in prompt  # the arg from the schema
    assert '"type": "string"' in prompt  # schema rendered as JSON
    assert "Goal: What is 23 * 19?" in prompt
    # The protocol contract must be taught.
    assert "final_answer" in prompt and "tool_call" in prompt


def test_empty_scratchpad_is_a_kickoff():
    assert "Begin" in render_scratchpad([])


def test_scratchpad_renders_thought_action_observation():
    steps = [
        SimpleNamespace(
            thought="compute it",
            action="tool_call",
            tool="calculator",
            args={"expression": "23*19"},
            observation="437",
        )
    ]
    pad = render_scratchpad(steps)
    assert "Thought: compute it" in pad
    assert "calculator" in pad
    assert "Observation: 437" in pad
