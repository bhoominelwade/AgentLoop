"""Slice 8 gate — the FastAPI surface.

TestClient: POST /run (LLM injected) -> 200 with answer + trace; GET /tools ->
200 listing the built-ins with schemas. No network, no API key.
"""

import json

import pytest
from fastapi.testclient import TestClient

from agentloop.llm import FakeClient
from agentloop.main import app, get_llm


def tool_call(tool: str, args: dict) -> str:
    return json.dumps(
        {"thought": "do it", "action": "tool_call", "tool": tool, "args": args}
    )


def final(answer: str) -> str:
    return json.dumps({"thought": "done", "action": "final_answer", "answer": answer})


@pytest.fixture
def client():
    # Default override so no test ever constructs the real AnthropicClient.
    # Tests that need a specific script just re-assign this key.
    app.dependency_overrides[get_llm] = lambda: FakeClient([final("noop")])
    c = TestClient(app)
    yield c
    app.dependency_overrides.clear()


def test_get_tools_lists_builtins_with_schemas(client):
    resp = client.get("/tools")
    assert resp.status_code == 200

    tools = resp.json()["tools"]
    names = {t["name"] for t in tools}
    assert {"calculator", "http_get"} <= names

    calc = next(t for t in tools if t["name"] == "calculator")
    assert calc["schema"]["type"] == "object"
    assert "expression" in calc["schema"]["properties"]


def test_post_run_returns_answer_and_trace(client):
    app.dependency_overrides[get_llm] = lambda: FakeClient(
        [tool_call("calculator", {"expression": "23*19"}), final("437")]
    )

    resp = client.post("/run", json={"goal": "What is 23 * 19?"})
    assert resp.status_code == 200

    body = resp.json()
    assert body["answer"] == "437"
    assert body["stopped"] == "final_answer"
    assert body["steps"] == 2
    assert len(body["trace"]) == 2
    assert body["trace"][0]["tool"] == "calculator"
    assert body["trace"][0]["observation"] == "437"


def test_post_run_respects_max_steps_override(client):
    # Always the same distinct-but-never-final call; max_steps=2 bounds it.
    app.dependency_overrides[get_llm] = lambda: FakeClient(
        [tool_call("calculator", {"expression": f"{i}+1"}) for i in range(10)]
    )

    resp = client.post("/run", json={"goal": "loop", "max_steps": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert body["stopped"] == "max_steps"
    assert body["steps"] == 2
    assert body["answer"] is None


def test_post_run_requires_goal(client):
    resp = client.post("/run", json={})
    assert resp.status_code == 422  # validation error from FastAPI/Pydantic
