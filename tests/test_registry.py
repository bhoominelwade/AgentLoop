"""Slice 1 gate — the tool registry, the single abstraction the loop talks to."""

from agentloop.registry import Registry


def make_registry() -> Registry:
    reg = Registry()

    @reg.tool(name="echo", description="Echo the given text back.")
    def echo(text: str) -> str:
        return text

    return reg


def test_registered_tool_appears_in_list_with_valid_schema():
    reg = make_registry()
    tools = reg.list()

    assert len(tools) == 1
    descriptor = tools[0]
    assert descriptor["name"] == "echo"
    assert descriptor["description"] == "Echo the given text back."

    schema = descriptor["schema"]
    assert schema["type"] == "object"
    assert "text" in schema["properties"]
    assert schema["properties"]["text"]["type"] == "string"
    assert schema["required"] == ["text"]


def test_execute_runs_the_tool():
    reg = make_registry()
    assert reg.execute("echo", {"text": "hi"}) == "hi"


def test_unknown_tool_returns_observation_not_exception():
    reg = make_registry()
    obs = reg.execute("nope", {})
    assert obs == "Unknown tool: nope"


def test_invalid_args_returns_observation_not_exception():
    reg = make_registry()
    # Missing the required 'text' field is a validation error, surfaced as an obs.
    obs = reg.execute("echo", {})
    assert "Invalid args for echo" in obs


def test_extra_args_rejected_as_observation():
    reg = make_registry()
    obs = reg.execute("echo", {"text": "hi", "surprise": 1})
    assert "Invalid args for echo" in obs


def test_raising_tool_becomes_observation():
    reg = Registry()

    @reg.tool(name="boom", description="Always raises.")
    def boom(x: str) -> str:
        raise RuntimeError("kaboom")

    obs = reg.execute("boom", {"x": "1"})
    assert obs.startswith("Error running boom:")
    assert "kaboom" in obs
