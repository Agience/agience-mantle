"""The SSE arm's key contract — the seam between encrypted lexical search and key custody.

`sse/` implements blind tokens, encrypted posting lists, and the narrowing that reads them —
deterministic, fast, and
encrypted, with no model and no embedding. That makes it the retrieval story for an embedding
consumer of the store. It is blind: the index holds HMAC'd tokens and encrypted postings, never
plaintext terms, so the server cannot read the vocabulary of a collection or confirm whether any
given term appears in it.

Every `sse/` module besides `router_accessor.py` — the vector-arm and custody integration —
depends on nothing but stdlib + `cryptography`. That includes `indexer.py` and
`narrowing.py`, which need a key and take :class:`SseKeyProvider` from here rather than `..oracle`,
the module carrying the grant verifier, the lattice-backed master key store, and the CRUDEASIO
mint/read policy. None of that is retrieval; all of it is custody.

Dependency direction: this module is the interface and knows nothing of grants, the lattice, or
Fernet. `oracle.OracleService` is one implementation of it; an embedding consumer supplies
another. The implementation depends on the interface, never the reverse — so nothing here
imports `..oracle`.

The refusals a provider raises — `MasterKeyUnavailable` and `MasterKeyMissing` — are exactly one
class object each and live in :mod:`..custody`, which defines them and nothing else. Duplicating
them here would give the same name two types, and every `except` clause naming one would silently
stop matching the other; defining them in `..oracle` instead, next to the raises, made
`narrowing.py` import the whole custodian to catch one name. A module that holds only the two names is what lets
both sides name the same class without either reaching the other.

Stdlib only. No `cryptography`, no sibling package.
"""
from __future__ import annotations

from typing import Any, Iterator, List, Protocol, runtime_checkable

__all__ = [
    "SseKeyProvider",
    "collection_sse_key",
    "collection_sse_keys",
    "each_version",
]


@runtime_checkable
class SseKeyProvider(Protocol):
    """Derives the per-principal SSE key that blinds tokens and encrypts posting lists.

    The whole interface `sse/` needs from key custody. `OracleService` satisfies it in the deployed
    platform — gating on the CRUDEASIO grant light cone, minting only under write actions, reading
    the master key from the lattice — and an embedding consumer supplies its own.

    `request` is opaque here on purpose — it carries the purpose/action/context the provider's
    policy reads (`oracle.KeyRequest` in the platform). Typing it concretely would drag the custody
    model back across this seam, which is the coupling this interface exists to cut.
    """

    def derive_sse_key(self, principal_id: str, request: Any) -> bytes:
        """A provider may also accept ``collection_id=`` (keyword), and then returns that
        collection's own SSE key: `OracleService` does, deriving it from the collection key, so
        postings are keyed per collection. A provider without it keeps one key per principal."""
        ...


def _accepts_collection(provider: Any) -> bool:
    """Does `provider.derive_sse_key` take `collection_id`? Read once per provider class: a search
    asks it twice per collection it reaches, and reading the signature each time cost a reader of
    thousands of collections a second."""
    fn = getattr(provider, "derive_sse_key", None)
    key = getattr(fn, "__func__", fn)
    try:
        held = _ACCEPTS.get(key)
    except TypeError:                       # an unhashable stand-in: read it each time
        return _reads_collection(fn)
    if held is None:
        held = _ACCEPTS[key] = _reads_collection(fn)
    return held


#: `_accepts_collection`'s answers, by the provider's `derive_sse_key` function.
_ACCEPTS: "dict" = {}


def _reads_collection(fn: Any) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "collection_id" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def each_version(provider: Any, collection_id: str, derive) -> Iterator[bytes]:
    """`derive(version=v)` for each version of the collection's key the request opens, newest
    first: an index entry is under the version it was written with, and a reader holds the ones
    written while it was reached. The newest is what writes use, and its refusal is raised. A
    provider without versions (`key_versions`) gives `derive()` alone."""
    versions = getattr(provider, "key_versions", None)
    if versions is None:
        yield derive()
        return
    newest, *older = versions(collection_id)
    yield derive(version=newest)
    for v in older:
        try:
            key = derive(version=v)
        except Exception:  # noqa: BLE001 — a version this reader does not hold: nothing to search
            continue
        yield key


def collection_sse_keys(provider: Any, principal_id: str, request: Any,
                        collection_id: str) -> List[bytes]:
    """`collection_sse_key` under each version of the collection's key the request opens,
    newest first (`each_version`)."""
    if not _accepts_collection(provider):
        return [provider.derive_sse_key(principal_id, request)]
    return list(each_version(provider, collection_id, lambda **v: provider.derive_sse_key(
        principal_id, request, collection_id=collection_id, **v)))


def collection_sse_key(provider: Any, principal_id: str, request: Any,
                       collection_id: str) -> bytes:
    """The SSE key for one collection: the provider's per-collection key when it offers one
    (the platform's `OracleService`), else its per-principal key, under which entries are still
    filtered to the collection they name."""
    if _accepts_collection(provider):
        return provider.derive_sse_key(principal_id, request, collection_id=collection_id)
    return provider.derive_sse_key(principal_id, request)
