"""Each MCP tool is a thin layer over an op its HTTP route calls too (Pharos design/components.md,
'One MCP standard for every component'): the op is the handler, the route maps HTTP onto it and the
tool maps MCP onto it, so neither holds logic the other lacks.

On Mantle the ops of an artifact tool are the core `Session`'s methods. `core.artifacts._call`
answers each core tool, one branch per tool, and `core.router` answers the core's routes; both
name the op they call (`s.read`, `s.create`, ...), so this reads the ops from their source and
keeps no table of its own.

Three checks, each held to what the tree has now:

* every op a core tool calls is an op some core route calls, so nothing is reachable through MCP
  alone;
* no tool calls a REST route handler (an endpoint the app registers): a tool off the core awaits
  the op its route awaits, so FastAPI's injection never reaches the MCP path; `CALLS_A_ROUTE`
  is empty and stays so;
* every argument a core tool declares is read on its path, apart from exactly `DROPPED`: those
  are accepted and then ignored, which a caller cannot tell. Reading one (or taking it out of the
  schema) means taking it out of `DROPPED`.

The two sets only shrink: a new tool that calls a route, or a new argument no op reads, fails
here.
"""
from __future__ import annotations

import ast
import inspect
from typing import Dict, Set

from mantle.core import artifacts as core_artifacts
from mantle.core import router as core_router
from mantle.routers import mcp_router

#: Tools answered by calling a REST route handler, not an op both share.
CALLS_A_ROUTE: frozenset = frozenset()

#: Arguments a core tool declares that nothing on its path reads.
DROPPED: Dict[str, Set[str]] = {}

#: Names on the session that are not ops.
_NOT_OPS = {"core", "principal", "reach", "seal", "bound"}


def _tree(module) -> ast.Module:
    return ast.parse(inspect.getsource(module))


def _ops(node: ast.AST) -> Set[str]:
    """The session methods `node` names (`s.read`, called or passed on)."""
    return {a.attr for a in ast.walk(node)
            if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id == "s"
            } - _NOT_OPS


def _branches() -> Dict[str, ast.If]:
    """Each core tool's branch of `core.artifacts._call` (what `call` answers with), by tool
    name (a tool may have two)."""
    call = next(n for n in _tree(core_artifacts).body
                if isinstance(n, ast.FunctionDef) and n.name == "_call")
    out: Dict[str, list] = {}
    for st in call.body:
        if not isinstance(st, ast.If):
            continue
        for c in ast.walk(st.test):
            if isinstance(c, ast.Compare) and isinstance(c.left, ast.Name) and c.left.id == "name":
                out.setdefault(c.comparators[0].value, []).append(st)
    return out


def _route_ops() -> Dict[str, Set[str]]:
    out = {}
    for n in _tree(core_router).body:
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for d in n.decorator_list:
            if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) \
                    and d.func.attr in ("get", "post", "put", "patch", "delete"):
                out["%s %s" % (d.func.attr.upper(), d.args[0].value)] = _ops(n)
    return out


def _keys_read(node: ast.AST, helpers: Dict[str, ast.FunctionDef]) -> Set[str]:
    """The `args` keys `node` reads: `args["k"]`, `args.get("k")`, `"k" in args`, and those of a
    module helper it hands `args` to."""
    out: Set[str] = set()
    for a in ast.walk(node):
        if isinstance(a, ast.Subscript) and isinstance(a.value, ast.Name) and a.value.id == "args" \
                and isinstance(a.slice, ast.Constant):
            out.add(a.slice.value)
        elif isinstance(a, ast.Call) and isinstance(a.func, ast.Attribute) and a.func.attr == "get" \
                and isinstance(a.func.value, ast.Name) and a.func.value.id == "args" \
                and a.args and isinstance(a.args[0], ast.Constant):
            out.add(a.args[0].value)
        elif isinstance(a, ast.Compare) and isinstance(a.left, ast.Constant) \
                and any(isinstance(c, ast.Name) and c.id == "args" for c in a.comparators):
            out.add(a.left.value)
        elif isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id in helpers \
                and any(isinstance(x, ast.Name) and x.id == "args" for x in a.args):
            out |= _keys_read(helpers[a.func.id], helpers)
    return out


_METHODS = ("get", "post", "put", "patch", "delete")


def _is_route(fn) -> bool:
    """Whether fn is a route handler: its own source declares it with `@<router>.<method>(...)`.
    Read from the source, so a test that reloads a module or rebuilds the app does not hide one."""
    module = inspect.getmodule(fn) if callable(fn) else None
    if module is None or not getattr(fn, "__name__", None):
        return False
    try:
        tree = _tree(module)
    except (OSError, TypeError):
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn.__name__
               and any(isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
                       and d.func.attr in _METHODS for d in n.decorator_list)
               for n in tree.body)


def _route_calls() -> Dict[str, Set[str]]:
    """Each tool branch of `mcp_router._call_tool` that calls a registered route endpoint, by tool,
    with the endpoints it calls."""
    module = inspect.getmodule(mcp_router)
    fn = next(n for n in _tree(mcp_router).body
              if isinstance(n, ast.AsyncFunctionDef) and n.name == "_call_tool")
    out: Dict[str, Set[str]] = {}
    for st in fn.body:
        if not (isinstance(st, ast.If) and isinstance(st.test, ast.Compare)
                and isinstance(st.test.left, ast.Name) and st.test.left.id == "name"
                and isinstance(st.test.comparators[0], ast.Constant)):
            continue
        for c in ast.walk(st):
            f = c.func if isinstance(c, ast.Call) else None
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                target = getattr(getattr(module, f.value.id, None), f.attr, None)
            elif isinstance(f, ast.Name):
                target = getattr(module, f.id, None)
            else:
                continue
            if _is_route(target):
                out.setdefault(st.test.comparators[0].value, set()).add(target.__name__)
    return out


def test_every_tool_off_the_core_awaits_an_op_not_a_route_handler():
    tools = {t["name"] for t in mcp_router.TOOLS}
    assert core_artifacts.TOOLS <= tools
    calls = _route_calls()
    assert set(calls) == CALLS_A_ROUTE, "tools that call a route handler: %r" % calls


def test_the_route_check_sees_a_handler_call():
    """A sweep that finds nothing would pass forever: a route handler named in a branch is seen."""
    from mantle.routers import artifacts_router, credentials_router
    assert _is_route(credentials_router.whoami)
    assert _is_route(artifacts_router.claim_next)
    assert not _is_route(artifacts_router.queue_claim)


def test_every_op_a_core_tool_calls_is_called_by_a_core_route():
    routes = _route_ops()
    reached = set().union(*routes.values())
    branches = _branches()
    assert set(branches) == set(core_artifacts.TOOLS), "every core tool has its branch in call"
    for tool, sts in branches.items():
        ops = set().union(*(_ops(st) for st in sts))
        assert ops, "%s calls no op" % tool
        alone = ops - reached
        assert not alone, "%s calls %s, which no core route calls" % (tool, sorted(alone))


def test_every_argument_a_core_tool_declares_is_read_or_listed_as_dropped():
    helpers = {n.name: n for n in _tree(core_artifacts).body if isinstance(n, ast.FunctionDef)}
    on_core = _keys_read(next(n for n in _tree(mcp_router).body
                              if isinstance(n, ast.FunctionDef) and n.name == "_on_core"), helpers)
    branches = _branches()
    dropped = {}
    for t in mcp_router.TOOLS:
        if t["name"] not in branches:
            continue
        declared = set(t["inputSchema"].get("properties", {}))
        read = on_core.union(*(_keys_read(st, helpers) for st in branches[t["name"]]))
        if declared - read:
            dropped[t["name"]] = declared - read
    assert dropped == DROPPED, (
        "arguments declared and never read, now: %r; listed: %r" % (dropped, DROPPED))


def test_a_create_s_description_is_kept_in_its_context_and_found_by_search(tmp_path):
    """create_artifact's description, like its name, goes into the context the core keeps, so search
    finds the artifact by its words."""
    import os

    from mantle.core.service import Core
    from mantle.core.store import Store

    secret = os.urandom(32)
    me = Core(Store(str(tmp_path / "core.db")), lambda: secret).session("ann")
    made = core_artifacts.call(me, "create_artifact", {"content_type": "text/markdown", "content": "body",
                                                       "description": "quarterly forecast"})
    assert core_artifacts.call(me, "get_artifact", {"artifact_id": made["id"]})["description"] == "quarterly forecast"
    hits = core_artifacts.call(me, "search", {"query": "forecast"})["results"]
    assert made["id"] in [h["id"] for h in hits]
