"""http_get — fetch a URL and return its body as text.

Bounded on purpose: a per-request timeout and a response-size cap keep the tool
safe to run unattended. Network and HTTP failures are returned *as the
observation string* (the tool never raises), so the agent can react to a 404 or
a timeout the same way it reacts to any other observation.
"""

from __future__ import annotations

import httpx

from agentloop.registry import registry

# Bounds — fixed module constants so the tool's args schema stays just {url}.
TIMEOUT_S = 10.0
MAX_CHARS = 10_000


@registry.tool(
    name="http_get",
    description="Fetch a URL with an HTTP GET and return the response body as text "
    "(truncated). Use for reading web pages or simple APIs.",
)
def http_get(url: str) -> str:
    """GET ``url`` and return its body text, or a descriptive error observation."""
    try:
        response = httpx.get(url, timeout=TIMEOUT_S, follow_redirects=True)
        response.raise_for_status()
    except httpx.TimeoutException:
        return f"Error: request to {url} timed out after {TIMEOUT_S}s."
    except httpx.HTTPStatusError as exc:
        return f"Error: {url} returned HTTP {exc.response.status_code}."
    except httpx.RequestError as exc:
        return f"Error: could not fetch {url}: {exc}."

    text = response.text
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + f"\n...[truncated at {MAX_CHARS} chars]"
    return text
