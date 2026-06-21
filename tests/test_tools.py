"""Slice 7 gate — built-in local tools.

calculator = 437 for 23*19 and rejects unsafe input; http_get returns text for a
mocked response and errors gracefully (as an observation) on timeout / 4xx.
"""

import httpx
import pytest

from agentloop.registry import registry
from agentloop.tools.calculator import calculator
from agentloop.tools.http_get import MAX_CHARS, http_get


# --- calculator -------------------------------------------------------------

def test_calculator_multiplies():
    assert calculator("23*19") == "437"


def test_calculator_handles_precedence_and_parens():
    assert calculator("2 + 3 * 4") == "14"
    assert calculator("(2 + 3) * 4") == "20"


def test_calculator_normalizes_integer_floats():
    assert calculator("10 / 2") == "5"  # 5.0 -> 5


def test_calculator_rejects_names():
    with pytest.raises(ValueError):
        calculator("__import__('os').system('echo hi')")


def test_calculator_rejects_function_calls():
    with pytest.raises(ValueError):
        calculator("len([1,2,3])")


def test_calculator_unsafe_input_is_observation_via_registry():
    obs = registry.execute("calculator", {"expression": "os.system('x')"})
    assert obs.startswith("Error running calculator:")


# --- http_get ---------------------------------------------------------------

def _patch_httpx(monkeypatch, handler):
    """Route httpx.get through a MockTransport using the given handler."""

    def fake_get(url, **kwargs):
        transport = httpx.MockTransport(handler)
        with httpx.Client(transport=transport) as client:
            return client.get(url, **{k: v for k, v in kwargs.items() if k != "timeout"})

    # http_get calls the module-level httpx.get; patch it on httpx itself.
    monkeypatch.setattr(httpx, "get", fake_get)


def test_http_get_returns_text(monkeypatch):
    def handler(request):
        return httpx.Response(200, text="hello world")

    _patch_httpx(monkeypatch, handler)
    assert http_get("http://example.com") == "hello world"


def test_http_get_truncates_large_body(monkeypatch):
    big = "x" * (MAX_CHARS + 500)

    def handler(request):
        return httpx.Response(200, text=big)

    _patch_httpx(monkeypatch, handler)
    out = http_get("http://example.com/big")
    assert "[truncated at" in out
    assert len(out) < len(big)


def test_http_get_4xx_is_graceful_observation(monkeypatch):
    def handler(request):
        return httpx.Response(404, text="nope")

    _patch_httpx(monkeypatch, handler)
    out = http_get("http://example.com/missing")
    assert out == "Error: http://example.com/missing returned HTTP 404."


def test_http_get_timeout_is_graceful_observation(monkeypatch):
    def fake_get(url, **kwargs):
        raise httpx.TimeoutException("timed out", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    out = http_get("http://slow.example.com")
    assert "timed out" in out


def test_builtins_registered_in_default_registry():
    names = {t["name"] for t in registry.list()}
    assert {"calculator", "http_get"} <= names
