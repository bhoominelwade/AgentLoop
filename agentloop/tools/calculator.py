"""calculator — evaluate an arithmetic expression, safely.

Uses an AST walk over a whitelist of node types instead of ``eval``, so input
like ``__import__('os').system('rm -rf /')`` is rejected, not executed. A
rejection raises ``ValueError``; the registry turns that into an observation.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from agentloop.registry import registry

# Whitelisted operators. Anything outside this map is rejected.
_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric literals are allowed.")
        return node.value
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Operator {type(node.op).__name__} is not allowed.")
        return op(_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unary operator {type(node.op).__name__} is not allowed.")
        return op(_eval_node(node.operand))
    raise ValueError(f"Expression element {type(node).__name__} is not allowed.")


@registry.tool(
    name="calculator",
    description="Evaluate a basic arithmetic expression (e.g. '23 * 19'). "
    "Supports + - * / // % ** and parentheses over numbers only.",
)
def calculator(expression: str) -> str:
    """Safely evaluate ``expression`` and return the result as a string."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Could not parse expression: {exc.msg}") from exc

    result = _eval_node(tree.body)
    # Normalize 437.0 -> 437 for clean integer results.
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)
