"""MCP adapter — register an MCP server's tools into the registry (Source B).

An MCP server advertises tools as ``{name, description, inputSchema}`` (a JSON
Schema for the arguments) and executes them via ``call_tool(name, arguments)``,
returning content blocks. This adapter reads those advertised tools and builds a
:class:`~agentloop.registry.Tool` for each, so the loop dispatches an MCP tool
through the very same ``registry.execute`` path as a local ``calculator``.

The ``client`` here is any object exposing ``list_tools()`` and
``call_tool(name, arguments)`` — the surface of an MCP ``ClientSession`` (a real
session is async and speaks JSON-RPC over stdio/SSE; this mirrors its shape so
the adapter is testable in-process and offline). Nothing in ``agent.py`` changes.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol

from pydantic import ConfigDict, create_model

from agentloop.registry import Registry, Tool

# JSON Schema primitive -> Python type, for building a validation model.
_JSON_TYPE: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


class MCPClient(Protocol):
    """The slice of an MCP session this adapter needs."""

    def list_tools(self) -> list[dict[str, Any]]:  # pragma: no cover - structural
        ...

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:  # pragma: no cover
        ...


def _model_from_json_schema(name: str, schema: dict[str, Any]) -> Any:
    """Build a Pydantic args model from an MCP tool's JSON inputSchema."""
    properties = schema.get("properties", {}) or {}
    required = set(schema.get("required", []) or [])

    fields: dict[str, Any] = {}
    for pname, pschema in properties.items():
        pytype = _JSON_TYPE.get(pschema.get("type"), str)
        if pname in required:
            fields[pname] = (pytype, ...)
        else:
            fields[pname] = (Optional[pytype], None)

    return create_model(
        f"{name}_Args",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def _extract_text(result: Any) -> str:
    """Flatten an MCP tool result into the observation string the loop expects.

    MCP returns ``{"content": [{"type": "text", "text": "..."}, ...]}``; we join
    the text blocks. Anything else is stringified.
    """
    if isinstance(result, dict) and isinstance(result.get("content"), list):
        texts = [
            block.get("text", "")
            for block in result["content"]
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if texts:
            return "".join(texts)
    return str(result)


def _make_func(client: MCPClient, tool_name: str):
    """Closure that calls the MCP server and returns an observation string."""

    def call(**kwargs: Any) -> str:
        result = client.call_tool(tool_name, kwargs)
        return _extract_text(result)

    return call


def register_mcp_tools(registry: Registry, client: MCPClient) -> list[str]:
    """Register every tool the MCP ``client`` advertises into ``registry``.

    Returns the names registered. After this, the tools are indistinguishable
    from local ones via ``registry.list()`` and run via ``registry.execute``.
    """
    names: list[str] = []
    for spec in client.list_tools():
        name = spec["name"]
        description = spec.get("description", "")
        input_schema = spec.get("inputSchema", {"type": "object", "properties": {}})

        args_model = _model_from_json_schema(name, input_schema)
        registry.register(
            Tool(
                name=name,
                description=description,
                func=_make_func(client, name),
                schema=input_schema,  # advertise the server's own JSON schema
                args_model=args_model,
            )
        )
        names.append(name)
    return names
