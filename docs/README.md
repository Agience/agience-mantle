# Agience Mantle documentation

Agience Mantle is a secure context manager: it keeps the context people and their agents work from as
artifacts, encrypted, versioned and shared only through grants. These pages describe what Mantle does and how
to use it.

The product's name and its one-line description are set once, in [product.json](product.json). Every page names
the product as that file does, and a test checks it.

## Pages

| page | what it covers |
|---|---|
| [api.md](api.md) | every HTTP operation, generated from the app's schema |
| [mcp.md](mcp.md) | every MCP tool and its inputs, generated from the server's tool list |
| [concepts.md](concepts.md) | the lattice, artifacts, edges, grants and events |
| [grants.md](grants.md) | grants and sharing: CRUDEASIO, propagation, deny, revoke |
| [events.md](events.md) | events and subscriptions: live and durable, cursors, filters |
| [deploy.md](deploy.md) | running a local shard: setup, keys, backup, restore |
| [what-the-server-can-see.md](what-the-server-can-see.md) | what a node stores, and what it and its operator can read under each key custody |
| [measuring-search.md](measuring-search.md) | how search is measured: the question sets, blind judging, rank and selection, and the comparisons with the baseline |

## Examples

A fenced block whose info string is `python example` is runnable. The suite runs each one, in a fresh
environment where the released wheel is the only `mantle`, and fails on any example that does not run. Blocks
marked only `python` are illustrations and are not run.

```python example
import mantle

print(mantle.__name__)
```
