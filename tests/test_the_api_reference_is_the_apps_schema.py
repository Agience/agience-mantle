"""docs/api.md is the app's own OpenAPI schema, rendered, and docs/mcp.md its MCP tool list: a route or a tool
changed without regenerating them fails here.

Regenerate with `python -m mantle.scripts.api_docs` from the repo root.
"""
from __future__ import annotations

import json

from mantle.main import app
from mantle.routers.mcp_router import TOOLS
from mantle.scripts.api_docs import DOCS, render, render_mcp


def test_the_api_page_is_the_schema_the_app_serves():
    product = json.loads((DOCS / "product.json").read_text(encoding="utf-8"))["name"]
    assert (DOCS / "api.md").read_text(encoding="utf-8") == render(app.openapi(), product), \
        "docs/api.md is stale: run python -m mantle.scripts.api_docs"


def test_a_changed_route_changes_the_page():
    schema = app.openapi()
    path = sorted(schema["paths"])[0]
    changed = json.loads(json.dumps(schema))
    op = next(iter(changed["paths"][path].values()))
    op["summary"] = "A summary no route has"
    assert "A summary no route has." in render(changed, "P")
    assert render(changed, "P") != render(schema, "P")


def test_the_mcp_page_is_the_tool_list_the_server_answers():
    product = json.loads((DOCS / "product.json").read_text(encoding="utf-8"))["name"]
    assert (DOCS / "mcp.md").read_text(encoding="utf-8") == render_mcp(TOOLS, product), \
        "docs/mcp.md is stale: run python -m mantle.scripts.api_docs"
    assert all("### %s" % t["name"] in render_mcp(TOOLS, product) for t in TOOLS)
