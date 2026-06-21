"""Prompt assembly — turns the registry + scratchpad into model-facing text.

Kept separate from both the LLM client (which only transports strings) and the
agent (which orchestrates), so the exact text handed to the model is unit-testable.
The system prompt teaches the action protocol and lists every tool with its JSON
schema; the scratchpad is the running (thought, action, observation) transcript.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid an import cycle at runtime
    from agentloop.registry import Registry


_PROTOCOL_RULES = """You are AgentLoop, a single-agent ReAct runtime.

Work toward the goal by reasoning, then taking ONE action per step. Each step you
must respond with EXACTLY ONE JSON object and nothing else — no prose, no markdown
fences, no extra keys. It must be one of these two shapes:

  {"thought": "<your reasoning>", "action": "tool_call", "tool": "<name>", "args": {<args>}}
  {"thought": "<your reasoning>", "action": "final_answer", "answer": "<final answer>"}

Rules:
- Use a tool_call to gather information you don't have.
- After a tool returns an Observation, read it and decide the next action.
- When you can answer the goal, emit a final_answer. Do not call tools you don't need.
- Invalid output, an unknown tool, or bad args come back as an Observation you must react to."""


def render_tools(registry: "Registry") -> str:
    """Render each tool as a name, description, and args JSON schema."""
    tools = registry.list()
    if not tools:
        return "No tools are available. You can only emit a final_answer."
    blocks = []
    for tool in tools:
        schema = json.dumps(tool["schema"], indent=2)
        blocks.append(
            f"- {tool['name']}: {tool['description']}\n  args schema: {schema}"
        )
    return "Available tools:\n" + "\n".join(blocks)


def build_system_prompt(registry: "Registry", goal: str) -> str:
    """Assemble the full system prompt: protocol rules + tools + the goal."""
    return "\n\n".join(
        [
            _PROTOCOL_RULES,
            render_tools(registry),
            f"Goal: {goal}",
        ]
    )


def render_scratchpad(steps: list) -> str:
    """Render the running transcript the model sees as the user turn.

    Each step contributes its Thought, Action, and Observation. An empty
    scratchpad (first step) yields a short kickoff instruction.
    """
    if not steps:
        return "Begin. Respond with your first action as a single JSON object."

    lines: list[str] = []
    for step in steps:
        lines.append(f"Thought: {step.thought}")
        if step.action == "tool_call":
            args = json.dumps(step.args or {})
            lines.append(f"Action: tool_call {step.tool} {args}")
        else:
            lines.append(f"Action: {step.action}")
        lines.append(f"Observation: {step.observation}")
    lines.append("\nRespond with your next action as a single JSON object.")
    return "\n".join(lines)
