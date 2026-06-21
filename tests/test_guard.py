"""Slice 3 gate — the step guard, proven without any LLM.

Stops at max_steps; stops when timeout exceeded (clock injected); stops after
N identical (tool, args); returns None within all limits.
"""

from agentloop.guard import StepGuard


class FakeClock:
    """A controllable monotonic clock for deterministic timeout tests."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_returns_none_within_all_limits():
    guard = StepGuard(max_steps=10, timeout_s=60, repeat_limit=3)
    guard.record_step()
    guard.record_action("calculator", {"expression": "1+1"})
    assert guard.should_stop() is None


def test_stops_at_max_steps():
    guard = StepGuard(max_steps=3)
    for _ in range(2):
        guard.record_step()
    assert guard.should_stop() is None
    guard.record_step()  # now at 3
    assert guard.should_stop() == "max_steps"


def test_stops_when_timeout_exceeded():
    clock = FakeClock(start=100.0)
    guard = StepGuard(timeout_s=60, clock=clock)
    assert guard.should_stop() is None
    clock.now = 159.0  # 59s elapsed, still within
    assert guard.should_stop() is None
    clock.now = 161.0  # 61s elapsed, exceeded
    assert guard.should_stop() == "timeout"


def test_stops_after_n_identical_actions():
    guard = StepGuard(repeat_limit=3)
    guard.record_action("calculator", {"expression": "1+1"})
    assert guard.should_stop() is None
    guard.record_action("calculator", {"expression": "1+1"})
    assert guard.should_stop() is None
    guard.record_action("calculator", {"expression": "1+1"})  # 3rd in a row
    assert guard.should_stop() == "loop_detected"


def test_repeat_counter_resets_on_different_action():
    guard = StepGuard(repeat_limit=3)
    guard.record_action("calculator", {"expression": "1+1"})
    guard.record_action("calculator", {"expression": "1+1"})
    guard.record_action("http_get", {"url": "http://x"})  # breaks the run
    guard.record_action("calculator", {"expression": "1+1"})
    assert guard.should_stop() is None


def test_arg_order_does_not_affect_repeat_detection():
    guard = StepGuard(repeat_limit=2)
    guard.record_action("t", {"a": 1, "b": 2})
    guard.record_action("t", {"b": 2, "a": 1})  # same args, different key order
    assert guard.should_stop() == "loop_detected"
