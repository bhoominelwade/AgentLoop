"""Slice 5 gate — a single step: LLM -> parse -> execute -> observe.

Scripted tool_call executes the tool and records the observation; scripted
final_answer sets done; scripted garbage records the retry observation and does
NOT crash.
"""

import json

from agentloop.agent import Agent
from agentloop.llm import FakeClient
from agentloop.protocol import RETRY_OBSERVATION
from agentloop.registry import Registry


def make_registry() -> Registry:
    reg = Registry()

    @reg.tool(name="calculator", description="Evaluate an arithmetic expression.")
    def calculator(expression: str) -> str:
        return str(eval(expression))  # noqa: S307 - test stub only

    return reg


def tool_call(tool: str, args: dict) -> str:
    return json.dumps(
        {"thought": "do it", "action": "tool_call", "tool": tool, "args": args}
    )


def final(answer: str) -> str:
    return json.dumps({"thought": "done", "action": "final_answer", "answer": answer})


def test_tool_call_step_executes_tool_and_records_observation():
    agent = Agent(
        llm=FakeClient([tool_call("calculator", {"expression": "23*19"})]),
        registry=make_registry(),
        goal="What is 23 * 19?",
    )
    step = agent.step()

    assert step.action == "tool_call"
    assert step.tool == "calculator"
    assert step.args == {"expression": "23*19"}
    assert step.observation == "437"
    assert step.done is False
    assert agent.steps == [step]  # appended to the scratchpad


def test_final_answer_step_marks_done():
    agent = Agent(
        llm=FakeClient([final("The result is 437.")]),
        registry=make_registry(),
        goal="What is 23 * 19?",
    )
    step = agent.step()

    assert step.action == "final_answer"
    assert step.done is True
    assert step.observation == "The result is 437."
    assert agent.answer == "The result is 437."


def test_garbage_records_retry_observation_without_crashing():
    agent = Agent(
        llm=FakeClient(["I am not JSON, I am free prose."]),
        registry=make_registry(),
        goal="anything",
    )
    step = agent.step()  # must not raise

    assert step.action == "invalid"
    assert step.observation == RETRY_OBSERVATION
    assert step.done is False


def test_unknown_tool_step_records_observation():
    agent = Agent(
        llm=FakeClient([tool_call("nope", {})]),
        registry=make_registry(),
        goal="anything",
    )
    step = agent.step()
    assert step.observation == "Unknown tool: nope"
    assert step.done is False


def test_step_uses_growing_scratchpad():
    agent = Agent(
        llm=FakeClient([tool_call("calculator", {"expression": "1+1"}), final("2")]),
        registry=make_registry(),
        goal="add",
    )
    agent.step()
    agent.step()
    # On the second call the scratchpad handed to the LLM contains step 1's work.
    second_scratchpad = agent.llm.calls[1][1]
    assert "Observation: 2" in second_scratchpad or "Observation: 2" in second_scratchpad
    assert "Thought: do it" in second_scratchpad
