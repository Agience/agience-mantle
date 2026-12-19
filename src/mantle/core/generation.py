"""How a generated version was made (Pharos architecture §22.1): the model, tokens, wall time,
effort and acting agent a writer states on a write, each optional.

A write carries them as ``generation``. On an artifact the core holds they are kept in the
version's sealed record, so they are signed with it; on one the current store holds they are kept
on the version's document (`writing`). Either way a read of that version returns them, and a later
version carries only what its own write stated. They are the writer's statement, not a
measurement: the store checks their types and keeps what it is told.
"""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError


class Generation(BaseModel):
    """How the version was made, as its writer states it. Every field is optional; a field this
    model does not name is refused."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model: Optional[str] = Field(None, max_length=200,
                                 description="The model that produced the text, as its provider "
                                             "names it.")
    tokens_in: Optional[NonNegativeInt] = Field(None, description="Input tokens read.")
    tokens_out: Optional[NonNegativeInt] = Field(None, description="Output tokens produced.")
    tokens_cache_read: Optional[NonNegativeInt] = Field(
        None, description="Input tokens served from a prompt cache, where the provider reports them.")
    tokens_cache_write: Optional[NonNegativeInt] = Field(
        None, description="Input tokens written to a prompt cache, where the provider reports them.")
    wall_ms: Optional[NonNegativeInt] = Field(
        None, description="Wall-clock time from the request to the last output, in milliseconds.")
    effort: Optional[str] = Field(None, max_length=64,
                                  description="The reasoning effort asked for, in the provider's terms.")
    agent: Optional[str] = Field(None, max_length=200,
                                 description="The acting agent (a session, operator or delegate), "
                                             "which may differ from the principal the write is "
                                             "made as.")


#: The field's description on every write that takes it.
DESCRIPTION = ("How this version was made, as its writer states it (model, tokens, wall time, "
               "effort, acting agent), each optional. Kept with this version only, and returned "
               "on its read.")


#: What the write in progress stated, for the current store's writes (`writing`).
_stated: ContextVar[Optional[Dict[str, Any]]] = ContextVar("generation_stated", default=None)


@contextlib.contextmanager
def writing(made: Optional[Dict[str, Any]]) -> Iterator[None]:
    """The current store's artifact writes inside this block were made as ``made`` (`checked`):
    a new version takes it, or none when ``made`` is None, and a write in place sets it only when
    ``made`` states one, so a version keeps its own generation until its next version."""
    token = _stated.set(made)
    try:
        yield
    finally:
        _stated.reset(token)


def stated() -> Optional[Dict[str, Any]]:
    """What the write in progress stated (`writing`), or None."""
    return _stated.get()


def checked(value: Any) -> Optional[Dict[str, Any]]:
    """``value`` as the record keeps it: the fields stated, or None when none is. A value that is
    not an object, names a field `Generation` does not, or has a field of the wrong type raises
    ValueError naming it."""
    if value is None:
        return None
    if isinstance(value, Generation):
        stated = value
    elif isinstance(value, dict):
        try:
            stated = Generation.model_validate(value)
        except ValidationError as bad:
            raise ValueError("generation: " + "; ".join(
                "%s %s" % (".".join(str(p) for p in e["loc"]), e["msg"]) for e in bad.errors())
                ) from None
    else:
        raise ValueError("generation is an object")
    return stated.model_dump(exclude_none=True) or None
