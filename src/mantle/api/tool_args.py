"""An MCP tool's arguments, declared once as the op's parameters, and the `inputSchema` derived
from them.

Each tool names a model of its op's parameters: the route's own request model, with the route's
path parameters beside it, or, for a tool the core answers, the model `mantle.core.artifacts`
declares. `input_schema` turns that model into the JSON Schema `tools/list` serves, so a field
added to the op is an input the tool takes, with no second copy of the schema to keep in step.
"""
from __future__ import annotations

from typing import Any, Dict, Type

from pydantic import BaseModel, ConfigDict

_NULL = {"type": "null"}


class ToolArgs(BaseModel):
    """A tool's arguments: an argument the tool does not name is refused."""
    model_config = ConfigDict(extra="forbid")


def _plain(spec: Dict[str, Any]) -> Dict[str, Any]:
    """One property as a client reads it: no generated title, an optional value as its own
    type rather than "it or null", no null default, and an open object as plain ``object``."""
    out = {k: v for k, v in spec.items() if k != "title"}
    either = out.get("anyOf")
    if isinstance(either, list) and _NULL in either:
        rest = [s for s in either if s != _NULL]
        if len(rest) == 1:
            del out["anyOf"]
            out = {**rest[0], **out}
    if "default" in out and out["default"] is None:
        del out["default"]
    if out.get("type") == "object" and out.get("additionalProperties") is True:
        del out["additionalProperties"]
    return out


def input_schema(model: Type[BaseModel]) -> Dict[str, Any]:
    """The tool's `inputSchema`: ``model``'s fields, each as `_plain` gives it, and no other."""
    schema = model.model_json_schema()
    out: Dict[str, Any] = {
        "type": "object",
        "properties": {name: _plain(spec) for name, spec in schema["properties"].items()},
    }
    if schema.get("required"):
        out["required"] = list(schema["required"])
    out["additionalProperties"] = False
    return out
