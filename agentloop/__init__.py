"""AgentLoop — a single-agent ReAct runtime.

A goal goes in; the agent reasons -> acts -> observes in a loop until it
answers or a step guard stops it. Tools arrive through a single registry that
abstracts over *where* a tool comes from (local functions today, MCP servers
tomorrow); the loop only ever talks to that registry.

Public exports grow slice by slice as the runtime is built.
"""

__version__ = "0.1.0"

from agentloop.registry import Registry, Tool, registry
from agentloop.protocol import (
    Action,
    ToolCall,
    FinalAnswer,
    ProtocolError,
    parse,
)
from agentloop.guard import StepGuard, StopReason

__all__: list[str] = [
    "Registry",
    "Tool",
    "registry",
    "Action",
    "ToolCall",
    "FinalAnswer",
    "ProtocolError",
    "parse",
    "StepGuard",
    "StopReason",
]
