"""The tool registry — the single abstraction the loop talks to.

The loop only ever calls ``registry.list()`` and ``registry.execute(name, args)``.
It never knows or cares where a tool came from: a decorated local function or a
remote MCP server both fill the *same* registry under the *same* interface.

Every failure mode here returns an *observation string*, never an exception, so
the agent can react to it on the next step.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import ConfigDict, ValidationError, create_model


@dataclass
class Tool:
    """A named, schema-described callable available via the registry."""

    name: str
    description: str
    func: Callable[..., Any]
    schema: dict[str, Any]
    # Pydantic model used to validate/coerce ``args`` before calling ``func``.
    args_model: Any

    def describe(self) -> dict[str, Any]:
        """The public, source-agnostic view rendered into prompts and /tools."""
        return {
            "name": self.name,
            "description": self.description,
            "schema": self.schema,
        }


def _model_from_signature(name: str, func: Callable[..., Any]) -> Any:
    """Derive a Pydantic args model from a function signature.

    Each parameter becomes a field; its annotation is the type and its default
    (if any) the field default. Unannotated params fall back to ``str``.
    """
    sig = inspect.signature(func)
    fields: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        annotation = (
            param.annotation
            if param.annotation is not inspect.Parameter.empty
            else str
        )
        default = (
            param.default
            if param.default is not inspect.Parameter.empty
            else ...
        )
        fields[pname] = (annotation, default)
    # Forbid extra keys so unexpected args become observations, not silent drops.
    return create_model(
        f"{name}_Args",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


class Registry:
    """Holds tools and dispatches calls to them, regardless of source."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(
        self, name: str, description: str
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: register ``func`` as a tool with a signature-derived schema."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            args_model = _model_from_signature(name, func)
            schema = args_model.model_json_schema()
            self.register(
                Tool(
                    name=name,
                    description=description,
                    func=func,
                    schema=schema,
                    args_model=args_model,
                )
            )
            return func

        return decorator

    def register(self, tool: Tool) -> None:
        """Register a pre-built Tool. Used by non-decorator sources (e.g. MCP)."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list(self) -> list[dict[str, Any]]:
        """All registered tools as source-agnostic descriptors."""
        return [t.describe() for t in self._tools.values()]

    def execute(self, name: str, args: dict[str, Any]) -> str:
        """Run a tool by name with validated args; always return an observation.

        Unknown tool, invalid args, or a raising tool are all turned into a
        descriptive observation string — never a propagated exception.
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"Unknown tool: {name}"

        try:
            validated = tool.args_model(**(args or {}))
        except ValidationError as exc:
            return f"Invalid args for {name}: {_format_validation_error(exc)}"
        except TypeError as exc:
            return f"Invalid args for {name}: {exc}"

        try:
            result = tool.func(**validated.model_dump())
        except Exception as exc:  # tool failures are observations, not crashes
            return f"Error running {name}: {exc}"

        return result if isinstance(result, str) else str(result)


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


# The default, process-wide registry that built-in tools decorate.
registry = Registry()
