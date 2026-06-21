"""Tool sources — adapters that fill the registry from somewhere other than a
decorated local function.

The registry is the socket; ``agentloop.tools`` is a lamp wired straight in;
this package is the standard plug. ``mcp_source`` connects to an MCP server,
reads its advertised tools + schemas, and registers each into the *same*
registry under the *same* interface — the loop sees no difference.
"""
