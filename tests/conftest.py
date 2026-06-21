"""Shared pytest configuration.

Ensures the repo root is importable so ``import agentloop`` works when pytest is
run from anywhere. No fixtures are needed yet; tools and the LLM are faked
per-test, so the whole suite runs offline and free.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_sessionfinish(session, exitstatus):
    """Treat an empty suite as success (exit 0), not pytest's "no tests" (exit 5).

    Slice 0's gate is "collects 0 tests, exit 0": a wired-but-empty suite is a
    pass, not a failure. Once real tests exist this hook never triggers.
    """
    if exitstatus == 5:
        session.exitstatus = 0
