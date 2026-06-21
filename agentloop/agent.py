"""The agent — the ReAct loop itself.

``step()`` is one pass: LLM -> parse -> (execute tool | finish) -> record an
observation onto the scratchpad. ``run()`` repeats ``step()`` under a
:class:`StepGuard` until a final answer is emitted or the guard stops the run.

The loop only ever talks to the registry (``execute``) and the protocol
(``parse``); it never imports a tool or knows a tool's source.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from agentloop.guard import StepGuard
from agentloop.llm import LLMClient
from agentloop.prompt import build_system_prompt, render_scratchpad
from agentloop.protocol import FinalAnswer, ProtocolError, ToolCall, parse
from agentloop.registry import Registry


@dataclass
class Step:
    """One recorded pass of reason -> act -> observe, as it enters the trace."""

    step: int
    thought: str
    action: str  # "tool_call" | "final_answer" | "invalid"
    observation: str
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    done: bool = False

    def to_trace(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("done")  # internal control flag, not part of the public trace
        return d


@dataclass
class RunResult:
    """The outcome of a run: the answer (if any), why it stopped, and the trace."""

    answer: str | None
    stopped: str  # "final_answer" | "max_steps" | "timeout" | "loop_detected"
    steps: int
    trace: list[dict[str, Any]]


class Agent:
    """A single agent that runs one goal through the ReAct loop."""

    def __init__(
        self,
        llm: LLMClient,
        registry: Registry,
        goal: str = "",
        max_steps: int = 10,
        timeout_s: float = 60.0,
        repeat_limit: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.goal = goal
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.repeat_limit = repeat_limit
        self._clock = clock

        self.steps: list[Step] = []
        self.answer: str | None = None

    def step(self) -> Step:
        """Run one reason -> act -> observe pass and append it to the scratchpad.

        Every failure mode — malformed output, unknown tool, bad args, a raising
        tool — becomes an observation recorded on the step, never an exception.
        """
        n = len(self.steps) + 1
        system = build_system_prompt(self.registry, self.goal)
        scratchpad = render_scratchpad(self.steps)
        raw = self.llm.complete(system, scratchpad)

        try:
            action = parse(raw)
        except ProtocolError as err:
            # Protocol violation: record the retry observation, consume the step.
            step = Step(step=n, thought="", action="invalid", observation=err.observation)
            self.steps.append(step)
            return step

        if isinstance(action, ToolCall):
            observation = self.registry.execute(action.tool, action.args)
            step = Step(
                step=n,
                thought=action.thought,
                action="tool_call",
                tool=action.tool,
                args=action.args,
                observation=observation,
            )
        else:  # FinalAnswer
            assert isinstance(action, FinalAnswer)
            self.answer = action.answer
            step = Step(
                step=n,
                thought=action.thought,
                action="final_answer",
                observation=action.answer,
                done=True,
            )

        self.steps.append(step)
        return step

    def run(self, goal: str | None = None) -> RunResult:
        """Loop ``step()`` under the guard until done or a stop condition fires."""
        if goal is not None:
            self.goal = goal
        # Fresh per-run state so an Agent instance can be reused.
        self.steps = []
        self.answer = None
        guard = StepGuard(
            max_steps=self.max_steps,
            timeout_s=self.timeout_s,
            repeat_limit=self.repeat_limit,
            clock=self._clock,
        )

        while True:
            stop = guard.should_stop()
            if stop is not None:
                return self._result(stop)

            step = self.step()
            guard.record_step()
            if step.action == "tool_call":
                guard.record_action(step.tool or "", step.args)

            if step.done:
                return self._result("final_answer")

    def _result(self, stopped: str) -> RunResult:
        return RunResult(
            answer=self.answer if stopped == "final_answer" else None,
            stopped=stopped,
            steps=len(self.steps),
            trace=[s.to_trace() for s in self.steps],
        )
