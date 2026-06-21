"""Slice 6 gate — the loop.

[tool_call, final_answer] -> correct answer, stopped='final_answer', 2 steps;
infinite identical calls -> loop_detected; endless distinct calls -> max_steps;
and (bonus) timeout via an injected clock.
"""

import json

from agentloop.agent import Agent
from agentloop.llm import FakeClient
from agentloop.registry import Registry


def make_registry() -> Registry:
    reg = Registry()

    @reg.tool(name="calculator", description="Evaluate an arithmetic expression.")
    def calculator(expression: str) -> str:
        return str(eval(expression))  # noqa: S307 - test stub only

    @reg.tool(name="noop", description="Return ok.")
    def noop(n: int) -> str:
        return "ok"

    return reg


def tool_call(tool: str, args: dict) -> str:
    return json.dumps(
        {"thought": "do it", "action": "tool_call", "tool": tool, "args": args}
    )


def final(answer: str) -> str:
    return json.dumps({"thought": "done", "action": "final_answer", "answer": answer})


def test_happy_path_returns_answer_in_two_steps():
    agent = Agent(
        llm=FakeClient([tool_call("calculator", {"expression": "23*19"}), final("437")]),
        registry=make_registry(),
    )
    result = agent.run(goal="What is 23 * 19?")

    assert result.answer == "437"
    assert result.stopped == "final_answer"
    assert result.steps == 2
    assert len(result.trace) == 2
    assert result.trace[0]["action"] == "tool_call"
    assert result.trace[0]["observation"] == "437"
    assert result.trace[1]["action"] == "final_answer"


def test_infinite_identical_calls_trip_loop_detected():
    # Always the same (tool, args); FakeClient repeats its last response forever.
    agent = Agent(
        llm=FakeClient([tool_call("calculator", {"expression": "1+1"})]),
        registry=make_registry(),
        repeat_limit=3,
        max_steps=10,
    )
    result = agent.run(goal="loop forever")

    assert result.stopped == "loop_detected"
    assert result.answer is None
    assert result.steps == 3  # stopped right after the 3rd identical action


def test_endless_distinct_calls_hit_max_steps():
    # Each response differs (arg changes), so loop detection never fires.
    responses = [tool_call("noop", {"n": i}) for i in range(50)]
    agent = Agent(
        llm=FakeClient(responses),
        registry=make_registry(),
        max_steps=10,
        repeat_limit=3,
    )
    result = agent.run(goal="never finish")

    assert result.stopped == "max_steps"
    assert result.answer is None
    assert result.steps == 10
    assert len(result.trace) == 10


def test_timeout_stops_the_run():
    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            # Advance 100s on every read so the second guard check is over budget.
            t = self.now
            self.now += 100.0
            return t

    agent = Agent(
        llm=FakeClient([tool_call("noop", {"n": 1})]),
        registry=make_registry(),
        timeout_s=60,
        max_steps=10,
        clock=Clock(),
    )
    result = agent.run(goal="slow")
    assert result.stopped == "timeout"


def test_garbage_then_recovery_still_answers():
    agent = Agent(
        llm=FakeClient(["not json", final("recovered")]),
        registry=make_registry(),
        max_steps=10,
    )
    result = agent.run(goal="recover")
    assert result.stopped == "final_answer"
    assert result.answer == "recovered"
    assert result.steps == 2
    assert result.trace[0]["action"] == "invalid"


def test_run_is_reusable_resets_state():
    agent = Agent(
        llm=FakeClient([final("first")]),
        registry=make_registry(),
    )
    first = agent.run(goal="a")
    assert first.answer == "first"
    # Re-run with a fresh scripted client; prior steps must not leak in.
    agent.llm = FakeClient([final("second")])
    second = agent.run(goal="b")
    assert second.answer == "second"
    assert second.steps == 1
