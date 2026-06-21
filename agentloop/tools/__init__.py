"""Built-in local tools, registered into the default registry on import.

Importing this package decorates ``calculator`` and ``http_get`` onto
``agentloop.registry.registry``. These are the "Source A" (decorated local
functions) tools; the MCP adapter later fills the *same* registry as "Source B".
"""

from agentloop.tools.calculator import calculator
from agentloop.tools.http_get import http_get

__all__ = ["calculator", "http_get"]
