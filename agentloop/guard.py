"""The step guard — the rules that can terminate a run before a final answer.

A separate, LLM-free object so termination is *provable* in isolation. A run
terminates when any of these fire:

1. ``step_count >= max_steps``      -> ``"max_steps"``
2. wall-clock > ``timeout_s``       -> ``"timeout"``
3. same ``(tool, args)`` N in a row -> ``"loop_detected"``  (ReAct's classic stuck-rerun)

(The fourth terminator — a ``final_answer`` — is success, handled by the agent,
not the guard.)
"""

from __future__ import annotations

import json
import time
from typing import Callable, Literal

StopReason = Literal["max_steps", "timeout", "loop_detected"]


class StepGuard:
    """Bounds a run by step count, wall-clock time, and repeated actions.

    The clock is injectable so timeout behaviour is unit-testable without sleeping.
    """

    def __init__(
        self,
        max_steps: int = 10,
        timeout_s: float = 60.0,
        repeat_limit: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.repeat_limit = repeat_limit
        self._clock = clock

        self.step_count = 0
        self._start = clock()
        self._last_key: str | None = None
        self._repeat_run = 0

    def record_step(self) -> None:
        """Count one completed pass of reason -> act -> observe."""
        self.step_count += 1

    def record_action(self, tool: str, args: dict) -> None:
        """Track consecutive identical ``(tool, args)`` actions for loop detection."""
        key = self._action_key(tool, args)
        if key == self._last_key:
            self._repeat_run += 1
        else:
            self._last_key = key
            self._repeat_run = 1

    def should_stop(self) -> StopReason | None:
        """Return the reason to stop, or ``None`` if still within all limits."""
        if self.step_count >= self.max_steps:
            return "max_steps"
        if self._clock() - self._start > self.timeout_s:
            return "timeout"
        if self._repeat_run >= self.repeat_limit:
            return "loop_detected"
        return None

    @staticmethod
    def _action_key(tool: str, args: dict) -> str:
        # Canonical JSON so {"a":1,"b":2} and {"b":2,"a":1} compare equal.
        return tool + "::" + json.dumps(args or {}, sort_keys=True, default=str)
