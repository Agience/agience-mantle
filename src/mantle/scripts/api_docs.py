"""Write docs/api.md and docs/mcp.md, the HTTP and MCP references, from what the app serves.

The pages are generated, never edited by hand: `render` turns the schema the app serves at
`/openapi.json` into Markdown, one section per tag and one entry per operation, and `render_mcp`
turns the tool list `/mcp` answers `tools/list` with into one entry per tool, with its inputs.
`tests/test_the_api_reference_is_the_apps_schema.py` fails when a page and what it is made from differ.
Run it from the repo root after changing a route:

    python -m mantle.scripts.api_docs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

DOCS = Path(__file__).resolve().parents[3] / "docs"
METHODS = ("get", "post", "put", "patch", "delete")

EXAMPLE = '''```python example
from fastapi.testclient import TestClient

from mantle.main import app

schema = TestClient(app).get("/openapi.json").json()
assert "/artifacts/trash" in schema["paths"]
```'''


def _ref(schema: Dict[str, Any]) -> str:
    """A body or response schema's name: the component it refers to, else its type."""
    if "$ref" in schema:
        return "`%s`" % schema["$ref"].rsplit("/", 1)[-1]
    if schema.get("type") == "array" and isinstance(schema.get("items"), dict):
        return "list of %s" % _ref(schema["items"])
    return "`%s`" % schema.get("type", "object")


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _operation(method: str, path: str, op: Dict[str, Any]) -> List[str]:
    out = ["### %s %s" % (method.upper(), path), ""]
    if op.get("summary"):
        out += [op["summary"].rstrip(".") + ".", ""]
    if op.get("description"):
        out += [op["description"].strip(), ""]
    params = op.get("parameters") or []
    if params:
        out += ["| parameter | in | required | description |", "|---|---|---|---|"]
        for p in params:
            out.append("| `%s` | %s | %s | %s |" % (
                p["name"], p["in"], "yes" if p.get("required") else "no",
                _one_line(p.get("description", "")).replace("|", "\\|")))
        out.append("")
    body = op.get("requestBody", {}).get("content", {})
    for media, spec in sorted(body.items()):
        out += ["Body: %s, %s." % (media, _ref(spec.get("schema", {}))), ""]
    codes = []
    for code, resp in sorted(op.get("responses", {}).items()):
        content = resp.get("content", {}).get("application/json")
        codes.append("`%s`%s" % (code, " %s" % _ref(content["schema"]) if content and content.get("schema") else ""))
    if codes:
        out += ["Responses: " + ", ".join(codes) + ".", ""]
    if not op.get("security"):
        out += ["Needs no credentials.", ""]
    return out


def render(schema: Dict[str, Any], product: str) -> str:
    """docs/api.md for schema: an overview, then each tag's operations, by path then method."""
    tagged: Dict[str, List[str]] = {}
    for path, item in sorted(schema["paths"].items()):
        for method in METHODS:
            if method in item:
                op = item[method]
                tagged.setdefault((op.get("tags") or ["Other"])[0], []).extend(_operation(method, path, op))
    out = [
        "# HTTP API",
        "",
        "Every operation %s serves over HTTP, generated from the schema it serves at `/openapi.json`. "
        "A request carries an OAuth bearer token, or a DPoP-bound one, in its Authorization header. A request "
        "with no credentials is answered as an anonymous person, so an artifact the caller cannot read answers "
        "404, exactly as one that does not exist." % product,
        "",
        "The schema itself is the machine-readable form of this page:",
        "",
        EXAMPLE,
        "",
    ]
    for tag in sorted(tagged):
        out += ["## %s" % tag, ""] + tagged[tag]
    return "\n".join(out).rstrip() + "\n"


#: The ten tools a running node answers over `/mcp`, called on a node started from the wheel's own
#: commands. A bare node holds no queue type and no second shard, so the queue and fork tools are
#: shown answering an empty queue and an artifact with no fork.
NODE_EXAMPLE = '''```python example
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

bin_ = Path(sys.executable).parent
data = tempfile.mkdtemp()
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
url = "http://127.0.0.1:%d" % port
subprocess.run([bin_ / "mantle-init-keys", "--issuer", "http://localhost:%d" % port], cwd=data,
               check=True, capture_output=True)
token = subprocess.run([bin_ / "mantle-token", "--token-only", "--url", url], cwd=data, check=True,
                       capture_output=True, text=True).stdout.strip()
node = subprocess.Popen([bin_ / "mantle-serve", "--port", str(port)], cwd=data,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def http(method, path, body=None):
    req = urllib.request.Request(url + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + token,
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"null")


def tool(name, arguments):
    # One MCP tools/call over HTTP: a result, or an error the tool answered with.
    out = http("POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                "params": {"name": name, "arguments": arguments}})["result"]
    return out.get("isError", False), out.get("structuredContent", out)


try:
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/health", timeout=5)
            break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    desk = http("POST", "/artifacts", {"name": "Desk",
                                       "content_type": "application/vnd.agience.collection+json"})

    # whoami: the caller's own ids.
    failed, me = tool("whoami", {})
    assert not failed and me["principal_type"] == "user" and me["user_id"]

    # issue_grant, list_grants, revoke_grant: read on the Desk for another person, then taken back.
    failed, grant = tool("issue_grant", {"resource_id": desk["id"], "grantee_type": "user",
                                         "grantee_id": "bea", "can_read": True})
    assert not failed, grant
    failed, listed = tool("list_grants", {"resource_id": desk["id"]})
    assert not failed and any(g.get("grantee_id") == "bea" for g in listed["result"]), listed
    failed, revoked = tool("revoke_grant", {"grant_id": grant["id"]})
    assert not failed and revoked["state"] == "revoked", revoked

    # claim_next: the Desk holds no work item, so there is nothing to claim. renew_lease,
    # release_claim and settle_claim act only on an item the caller holds, and refuse any other.
    failed, claimed = tool("claim_next", {"collection_id": desk["id"], "runtime": "docs"})
    assert not failed and not claimed.get("artifact"), claimed
    for name, extra in (("renew_lease", {}), ("release_claim", {}),
                        ("settle_claim", {"outcome": "done"})):
        failed, answer = tool(name, {"artifact_id": desk["id"], "runtime": "docs", **extra})
        assert failed, (name, answer)

    # list_forks: one node made every edit, so the Desk has no fork, and settle_fork refuses one
    # it does not hold.
    failed, forks = tool("list_forks", {"artifact_id": desk["id"]})
    assert not failed and forks["forks"] == [], forks
    failed, answer = tool("settle_fork", {"artifact_id": desk["id"], "origin": "elsewhere", "seq": 1})
    assert failed, answer
finally:
    node.terminate()
    node.wait(30)
```'''


MCP_EXAMPLE = '''```python example
import os
import tempfile

from mantle.core.artifacts import call
from mantle.core.service import Core
from mantle.core.store import Store

secret = os.urandom(32)
core = Core(Store(os.path.join(tempfile.mkdtemp(), "core.db")), lambda: secret)
me = core.session("ann")
COLLECTION = "application/vnd.agience.collection+json"

# create_artifact: a collection, a note inside it, and a log that grows.
desk = call(me, "create_artifact", {"content_type": COLLECTION, "context": {"title": "Desk"}})
note = call(me, "create_artifact", {"content_type": "text/markdown", "context": {"title": "Plan"},
                                    "content": "Ship on Friday.", "container_id": desk["id"]})
log = call(me, "create_artifact", {"content_type": "text/plain", "context": {"title": "Log"},
                                   "container_id": desk["id"]})

# get_artifact, then update_artifact naming the version it read.
got = call(me, "get_artifact", {"artifact_id": note["id"]})
assert got["content"] == "Ship on Friday."
call(me, "update_artifact", {"artifact_id": note["id"], "content": "Ship on Monday.",
                             "if_match": got["version"]})

# get_children and list_artifacts: what a collection holds, and the caller's top artifacts.
assert {a["id"] for a in call(me, "get_children", {"artifact_id": desk["id"]})["items"]} == {note["id"], log["id"]}
assert [a["id"] for a in call(me, "list_artifacts", {})["items"]] == [desk["id"]]

# append_to_artifact: text added to the end, searchable as it grows.
call(me, "append_to_artifact", {"artifact_id": log["id"], "text": "started"})
assert call(me, "get_artifact", {"artifact_id": log["id"]})["content"] == "started"

# search: what the caller can read that matches.
assert note["id"] in [hit["id"] for hit in call(me, "search", {"query": "Monday"})["results"]]

# A named link (create_artifact with a relationship), list_links and remove_links.
call(me, "create_artifact", {"container_id": note["id"], "relationship": "depends_on",
                             "source_artifact_id": log["id"]})
assert [k["id"] for k in call(me, "list_links", {"artifact_id": note["id"]})["items"]] == [log["id"]]
assert call(me, "remove_links", {"artifact_id": note["id"], "relationship": "depends_on"})["removed"] == 1

# delete_artifact: gone for good.
assert call(me, "delete_artifact", {"artifact_id": note["id"]})["deleted"] is True
```'''


def _input(name: str, spec: Dict[str, Any], required: List[str]) -> str:
    kind = spec.get("type") or ("one of several" if "anyOf" in spec or "oneOf" in spec else "any")
    return "| `%s` | %s | %s | %s |" % (name, kind, "yes" if name in required else "no",
                                       _one_line(spec.get("description", "")).replace("|", "\\|"))


def render_mcp(tools: List[Dict[str, Any]], product: str) -> str:
    """docs/mcp.md for the tool list: an overview, a runnable example, then each tool and its inputs."""
    out = [
        "# MCP tools",
        "",
        "%s serves its store as Model Context Protocol tools at `/mcp` (Streamable HTTP, JSON-RPC 2.0), so any "
        "MCP client can read, write, search and share artifacts with no integration of its own. `mantle-mcp "
        "--data-dir DIR` serves the same tools over stdio for a desktop client. Each tool runs the same "
        "handler as its HTTP route, with the same grants and the same errors, and answers only with what the "
        "caller may read. This page is generated from the tool list the server answers `tools/list` with." % product,
        "",
        "The core answers the artifact tools in process, so they run without a server:",
        "",
        MCP_EXAMPLE,
        "",
        "The node answers whoami and the grant, queue and fork tools over `/mcp`. This example starts one "
        "from the package's own commands (`mantle-init-keys`, `mantle-token`, `mantle-serve`) and calls "
        "each. A bare node holds no queue type and no second shard, so the queue and fork tools are shown "
        "on an empty queue and an artifact with no fork:",
        "",
        NODE_EXAMPLE,
        "",
        "## Tools",
        "",
    ]
    for tool in tools:
        out += ["### %s" % tool["name"], "", (tool.get("description") or "").strip(), ""]
        schema = tool.get("inputSchema") or {}
        props = schema.get("properties") or {}
        if props:
            req = list(schema.get("required") or ())
            out += ["| input | type | required | description |", "|---|---|---|---|"]
            out += [_input(n, props[n], req) for n in props]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    from mantle.main import app
    from mantle.routers.mcp_router import TOOLS

    product = json.loads((DOCS / "product.json").read_text(encoding="utf-8"))["name"]
    (DOCS / "api.md").write_text(render(app.openapi(), product), encoding="utf-8", newline="\n")
    (DOCS / "mcp.md").write_text(render_mcp(TOOLS, product), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
