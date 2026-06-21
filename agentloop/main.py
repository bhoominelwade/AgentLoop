"""FastAPI surface — the public contract.

``POST /run``  runs a goal through the agent and returns ``{answer, stopped,
steps, trace}``. ``GET /tools`` lists every registered tool with its schema —
local and (later) MCP-sourced, indistinguishable.

The LLM client is provided via a FastAPI dependency so the gated test suite can
inject a FakeClient and exercise the real Agent offline. Importing this module
registers the built-in tools onto the default registry.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

import agentloop.tools  # noqa: F401 - registers calculator + http_get on import
from agentloop.agent import Agent
from agentloop.llm import AnthropicClient, LLMClient
from agentloop.registry import registry

app = FastAPI(
    title="AgentLoop",
    description="A single-agent ReAct runtime: reason -> act -> observe.",
    version="0.1.0",
)


class RunRequest(BaseModel):
    goal: str = Field(..., description="The objective to run the agent against.")
    max_steps: int | None = Field(
        default=None, ge=1, description="Optional override for the step cap."
    )


class RunResponse(BaseModel):
    answer: str | None
    stopped: str
    steps: int
    trace: list[dict[str, Any]]


def get_llm() -> LLMClient:
    """The LLM client used by /run. Overridden in tests with a FakeClient.

    Constructed lazily (only when a real run happens) so importing the app — and
    listing tools — never requires the Anthropic SDK or an API key.
    """
    return AnthropicClient()


@app.get("/tools")
def list_tools() -> dict[str, list[dict[str, Any]]]:
    """All registered tools with their JSON schemas, regardless of source."""
    return {"tools": registry.list()}


@app.post("/run", response_model=RunResponse)
def run(req: RunRequest, llm: LLMClient = Depends(get_llm)) -> RunResponse:
    """Run one goal through the ReAct loop and return the answer + trace."""
    max_steps = req.max_steps if req.max_steps is not None else 10
    agent = Agent(llm=llm, registry=registry, max_steps=max_steps)
    result = agent.run(goal=req.goal)
    return RunResponse(
        answer=result.answer,
        stopped=result.stopped,
        steps=result.steps,
        trace=result.trace,
    )
