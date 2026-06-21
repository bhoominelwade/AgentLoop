# AgentLoop

A single-agent **ReAct** runtime: a goal goes in; the agent **reasons → acts → observes** in a loop until it answers or a guard stops it. It demonstrates the primitive every agent framework is built on, clean enough to defend line-by-line.

Four ideas, made explicit:

1. **The reason/act/observe contract** — one JSON action per step.
2. **Tool dispatch from model output** — the runtime owns parsing, validation, and dispatch (prompted JSON, *not* native tool-calling — deliberately, so the mechanism is visible).
3. **Failures become observations, never crashes** — bad JSON, unknown tool, bad args are all fed back to the agent to react to; the server never falls over on model garbage.
4. **A tool's *source* is an implementation detail** — the loop only ever talks to one **registry**. Tools come from local decorated functions *and* MCP servers through that one registry, indistinguishably.

**Stack:** Python 3.11+, FastAPI, Pydantic, httpx · API-based LLMs only (Anthropic Claude primary) · no local models.

---

## Architecture

```
                 ┌─────────────────────────── the loop (agent.py) ───────────────────────────┐
   goal ──▶ build prompt ──▶ LLM.complete ──▶ parse(JSON) ──▶ action?                         │
                 ▲                              (protocol.py)    │                            │
                 │                                               ├─ tool_call ─▶ registry.execute(name, args) ─▶ observation ─┐
                 │                                               └─ final_answer ─▶ done                                       │
                 └──────────────── append (thought, action, observation) to scratchpad ◀──────────────────────────────────────┘
                                                          │
                                            ┌─────────────┴─────────────┐  the StepGuard can stop the loop at any point:
                                            │  guard.should_stop()       │  max_steps · timeout · repeated-action (loop_detected)
                                            └────────────────────────────┘

   registry  ◀── Source A: @registry.tool local functions  (calculator, http_get)
             ◀── Source B: MCP adapter (sources/mcp_source.py) — same interface, zero loop changes
```

The loop calls **only** `registry.list()` and `registry.execute(name, args)`. It never imports a tool or knows where one came from.

## Install & run

```bash
# from the repo root
pip install -e .            # core
pip install -e ".[anthropic]"   # + the Anthropic SDK for live runs

# run the test suite (offline, no API key, LLM + MCP are faked)
pytest

# serve the API
uvicorn agentloop.main:app --reload
# -> GET  http://127.0.0.1:8000/tools
# -> POST http://127.0.0.1:8000/run   {"goal": "What is 23 * 19?"}
```

Live runs use `AnthropicClient` and read `ANTHROPIC_API_KEY` from the environment. The whole gated test suite runs without it — every LLM call is a `FakeClient` and the MCP slice uses a fake in-process server.

## The action protocol

Each step the model returns **exactly one** JSON object, one of two shapes:

```json
{ "thought": "...", "action": "tool_call", "tool": "calculator", "args": { "expression": "23*19" } }
```
```json
{ "thought": "...", "action": "final_answer", "answer": "437" }
```

Prose, extra keys, malformed-but-fenced JSON, an unknown tool, or bad args are **not** crashes — each becomes an *observation the agent can react to* on the next step (which still consumes a step, so the guard always bounds the run).

## The step guard

A run terminates when any fire (`final_answer` is the success exit; the rest are the guard):

| Trigger | Default | `stopped` |
|---|---|---|
| `final_answer` emitted | — | `final_answer` |
| `step_count >= max_steps` | 10 | `max_steps` |
| wall-clock > `timeout_s` | 60s | `timeout` |
| same `(tool, args)` N times in a row | 3 | `loop_detected` |

The guard is a separate, LLM-free object — termination is provable in isolation (`tests/test_guard.py`).

## Annotated example trace

`POST /run` with `{"goal": "What is 23 * 19?"}` returns the full step-by-step trace. This is **real output** from the runtime:

```jsonc
{
  "answer": "437",
  "stopped": "final_answer",      // the loop ended on a final_answer, not a guard
  "steps": 2,
  "trace": [
    {
      "step": 1,
      "thought": "I need to multiply 23 by 19. I have a calculator tool.",
      "action": "tool_call",       // reason -> ACT: the model chose a tool
      "tool": "calculator",
      "args": { "expression": "23*19" },
      "observation": "437"         // OBSERVE: registry.execute ran the tool, fed back as the next step's input
    },
    {
      "step": 2,
      "thought": "The calculator returned 437. That answers the goal.",
      "action": "final_answer",    // having observed 437, the model answers
      "tool": null,
      "args": {},
      "observation": "437"
    }
  ]
}
```

One screen shows the whole thing: the **ReAct loop** (two reason→act→observe passes), a **tool dispatch** (`calculator` via the registry), and the **guard** present but not needed (`stopped: "final_answer"`).

## Adding tools — two sources, one registry

**Local function (Source A)** — a tool file + one decorator, zero loop changes:

```python
from agentloop.registry import registry

@registry.tool(name="calculator", description="Evaluate an arithmetic expression.")
def calculator(expression: str) -> str:
    ...
# the args schema is derived from the signature (Pydantic)
```

**MCP server (Source B)** — point the adapter at a server; its advertised tools land in the *same* registry under the *same* interface:

```python
from agentloop.registry import registry
from agentloop.sources.mcp_source import register_mcp_tools

register_mcp_tools(registry, mcp_client)   # reads the server's tools + JSON schemas
```

After either, `GET /tools` lists the tool with its schema and the loop dispatches it through `registry.execute` — **a local `calculator` and a remote MCP tool are indistinguishable to the agent.** That's the whole argument: tools come from local functions *and* MCP servers through one registry.

## Layout

```
agentloop/
  registry.py          # the abstraction: @tool, list(), execute() — failures -> observations
  protocol.py          # ToolCall / FinalAnswer, parse() -> Action or ProtocolError
  guard.py             # StepGuard: max_steps / timeout / loop_detected (no LLM)
  llm.py               # LLMClient protocol, FakeClient (tests), AnthropicClient (live)
  prompt.py            # system prompt (tools + schemas) + scratchpad rendering
  agent.py             # step() and run() — the ReAct loop; talks only to the registry
  tools/               # Source A: calculator, http_get (registered on import)
  sources/mcp_source.py# Source B: MCP adapter -> same registry
  main.py              # FastAPI: POST /run, GET /tools
tests/                 # one gate per slice; all offline (LLM + MCP faked)
```

## Design defense (the short version)

- **Why prompted JSON over native tool-calling?** You own dispatch, validation, and failures-as-observations; native calling hides the exact mechanism this project exists to demonstrate. (Production would likely use native tool-use — this shows the difference.)
- **Why decorated functions when MCP exists?** MCP is a tool *source*, not the agent. The registry is the abstraction; decorators and MCP both fill it. Two sources behind one interface prove the abstraction is real, not decorative.
- **Why the guard, and three triggers?** Cost + a termination guarantee; repeated-action specifically targets ReAct's most common failure (the stuck rerun).
- **Where does this break?** Single-threaded, no decomposition, no parallel sub-agents — the natural lead-in to a multi-agent runtime.

## Scope (kept tight on purpose)

**In:** one agent, one goal, one loop; the registry; the JSON protocol; the guard; a per-step trace; a FastAPI surface.
**Out:** multi-agent coordination / planning DAGs / parallelism; long-term or vector memory; streaming, human-in-the-loop approval, tool auth.
