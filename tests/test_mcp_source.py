"""Slice 9 gate — the MCP adapter (the "second source").

A fake in-process MCP server exposes one tool; the adapter registers it; the
registry shows it indistinguishably from a local tool; a run() scripted to call
it executes it and records the observation. And: the loop (agent.py) has zero
knowledge of MCP.
"""

import json
from pathlib import Path

from agentloop.agent import Agent
from agentloop.llm import FakeClient
from agentloop.registry import Registry
from agentloop.sources.mcp_source import register_mcp_tools


class FakeMCPServer:
    """A tiny in-process stand-in for an MCP ClientSession.

    Advertises one tool ('weather') with a JSON inputSchema and returns MCP-style
    content blocks from call_tool — no network, no async, no real server.
    """

    def __init__(self):
        self.calls = []

    def list_tools(self):
        return [
            {
                "name": "weather",
                "description": "Get the current weather for a city.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        city = arguments.get("city", "?")
        return {"content": [{"type": "text", "text": f"{city}: 21C and sunny"}]}


def tool_call(tool, args):
    return json.dumps(
        {"thought": "look it up", "action": "tool_call", "tool": tool, "args": args}
    )


def final(answer):
    return json.dumps({"thought": "done", "action": "final_answer", "answer": answer})


def test_adapter_registers_mcp_tool():
    reg = Registry()
    names = register_mcp_tools(reg, FakeMCPServer())
    assert names == ["weather"]

    tools = {t["name"]: t for t in reg.list()}
    assert "weather" in tools
    assert tools["weather"]["description"] == "Get the current weather for a city."
    assert "city" in tools["weather"]["schema"]["properties"]


def test_mcp_tool_is_indistinguishable_from_a_local_tool():
    reg = Registry()

    @reg.tool(name="calculator", description="Evaluate arithmetic.")
    def calculator(expression: str) -> str:
        return "ok"

    register_mcp_tools(reg, FakeMCPServer())

    # Both are just descriptors with name/description/schema — same shape.
    descriptors = reg.list()
    assert {d["name"] for d in descriptors} == {"calculator", "weather"}
    for d in descriptors:
        assert set(d.keys()) == {"name", "description", "schema"}


def test_execute_runs_the_mcp_tool_through_the_registry():
    reg = Registry()
    server = FakeMCPServer()
    register_mcp_tools(reg, server)

    obs = reg.execute("weather", {"city": "Paris"})
    assert obs == "Paris: 21C and sunny"
    assert server.calls == [("weather", {"city": "Paris"})]


def test_mcp_tool_bad_args_become_observation():
    reg = Registry()
    register_mcp_tools(reg, FakeMCPServer())
    obs = reg.execute("weather", {})  # missing required 'city'
    assert "Invalid args for weather" in obs


def test_full_run_drives_an_mcp_tool():
    reg = Registry()
    register_mcp_tools(reg, FakeMCPServer())

    agent = Agent(
        llm=FakeClient(
            [
                tool_call("weather", {"city": "Paris"}),
                final("It is 21C and sunny in Paris."),
            ]
        ),
        registry=reg,
    )
    result = agent.run(goal="What's the weather in Paris?")

    assert result.stopped == "final_answer"
    assert result.answer == "It is 21C and sunny in Paris."
    assert result.steps == 2
    assert result.trace[0]["tool"] == "weather"
    assert result.trace[0]["observation"] == "Paris: 21C and sunny"


def test_loop_has_zero_knowledge_of_mcp():
    # The payoff: the engine never mentions MCP. The source is an implementation
    # detail behind the registry, proven by filling it from a different source.
    agent_src = (Path(__file__).resolve().parent.parent / "agentloop" / "agent.py").read_text()
    assert "mcp" not in agent_src.lower()
