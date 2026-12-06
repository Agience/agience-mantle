"""MCP over Streamable HTTP — the lattice, reachable from anywhere that speaks MCP.

`mantle.agience.ai/mcp` exposes the store as Model Context Protocol tools, so any MCP client
(Claude, an IDE, an agent runtime) can use the lattice without a bespoke integration.

The surface is round: a client that can only read what something else put there has no use for
a store, so the tools cover the whole loop: `create_artifact`, `update_artifact` and
`delete_artifact` write, `recall` finds. Neither is a second implementation — each dispatches
into the same REST handler `POST`/`PATCH`/`DELETE /artifacts` use, so the self-grant, the
indexing, the field filters, the coverage ordering and every 400 are the API's own. A
collection is an artifact like any other (`content_type` `application/vnd.agience.collection+json`),
so these five tools are also the whole CRUD+recall surface for collections — there is no
second set of collection-shaped tools to keep in step with these.

Grants are managed here too: `issue_grant`, `revoke_grant` and `list_grants` dispatch into the
`/grants` handlers, so the admin check, the clamp to what the issuer holds, the group grantee and
the cache drop are the API's own. A grant written here updates the resolver's `grant_reach` rows in
the same store write, so the next check, in this request or any other, sees it. While Origin's
authority ledger is installed, issue and revoke answer as `POST`/`DELETE /grants` do there.

TRANSPORT. Streamable HTTP (the transport that replaced HTTP+SSE): a single endpoint where the client
POSTs JSON-RPC 2.0 and MAY open a GET stream for server-initiated messages. This server is
request/response only — it originates nothing — so `GET /mcp` answers 405 with an `Allow` header,
which the spec provides for precisely this case. Answering 200 with a stream that never emits is
worse than refusing: the client waits on a channel that will never carry anything.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from mantle.db.store import Database
from mantle.services.dependencies import AuthContext, get_auth, get_store_db, job_reach_of, offload_sync
from mantle.routers import artifacts_router as artifacts
from mantle.routers import grants_router as grants

logger = logging.getLogger(__name__)

mcp_router = APIRouter(prefix="/mcp", tags=["MCP"])

#: The spec revision this server implements. Echoed on `initialize`; a client asking for a version
#: we do not speak is answered with ours, and it decides whether to proceed.
PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "agience-mantle", "title": "Agience Mantle", "version": "1"}

# ── JSON-RPC 2.0 ──────────────────────────────────────────────────────────────────────────────
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

#: The most messages one batch may carry. Each message dispatches a tool under the caller's
#: principal, so an uncapped batch turns one request — one rate-limiter hit — into as many
#: store operations as the body can hold. A larger batch is refused whole, before any message
#: runs, rather than truncated: a partial batch would answer some ids and silently drop others.
MAX_BATCH = 32


def _result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class JsonRpcResponse(BaseModel):
    """The body of a `200` from this endpoint's scope, applied 2026-08-26.

    This operation published `"schema": {}`: a generated client received a JSON-RPC envelope
    and had no type for it, on the one transport where the envelope carries the ERROR as well as
    the result.

    `result` and `error` are mutually exclusive and exactly one is present — that is JSON-RPC,
    not a convention of this server. **A caller must branch on which key it got, not on the HTTP
    status**: a tool that fails answers `200` with `error` set, because the transport succeeded
    even though the call did not.

    Declared via `responses=`, never `response_model=`, for the reason the `/artifacts` audit
    recorded: `response_model` FILTERS, and `result` is deliberately open — every tool returns its
    own shape, so a model that narrowed it would silently drop the payload it exists to carry.
    """
    jsonrpc: str = Field("2.0", description="Always `2.0`.")
    id: Optional[Any] = Field(
        None, description="Echoes the request's `id`. `null` when the request could not be parsed "
                          "far enough to have one.")
    result: Optional[Any] = Field(
        None, description="Present on success. Its shape is the tool's, and is left open.")
    error: Optional[Dict[str, Any]] = Field(
        None, description="Present on failure: `{code, message}`. Its presence, rather than the "
                          "HTTP status, is how a caller learns the call failed.")


# ── the tool surface ──────────────────────────────────────────────────────────────────────────
#: Every entry names the REST handler it dispatches into. Adding a tool here must never mean adding
#: a query — if a tool needs data no endpoint exposes, add the endpoint first and call it.
TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_artifacts",
        "title": "List artifacts",
        "description": (
            "List artifacts the caller may act on, in id order unless `sort` names a field — NOT newest first, and not by "
            "relevance to anything. This tool matches on nothing; use `recall` to find something. "
            "Returns only what the caller's grants reach, so an artifact absent from this list "
            "may exist and simply not be visible."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content_type": {"type": "string",
                                 "description": "Exact MIME content_type filter. Omit for all."},
                "action": {"type": "string", "default": "read",
                           "description": "CRUDEASIO action to filter by (read, create, update, …)."},
                "sort": {"type": "string",
                         "description": "A field to page by, lowest first, then oldest first: the "
                                        "artifact's own field, else its context's; `-field` for "
                                        "highest first. Needs content_type."},
                "limit": {"type": "integer", "default": 100, "minimum": 1, "maximum": 1000,
                          "description": "Page size."},
                "offset": {"type": "integer", "default": 0, "minimum": 0,
                           "description": "How many authorized artifacts to skip."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_artifact",
        "title": "Get an artifact",
        "description": (
            "Read one artifact by id, including its context and provenance. `version` is the "
            "tag `update_artifact` takes as `if_match` to write only over this version."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}},
            "required": ["artifact_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_children",
        "title": "List collection members",
        "description": ("List the artifacts contained by a collection artifact. A page with more "
                        "after it carries `next_cursor`: send it as `cursor` for the next page."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "content_type": {"type": "string", "description": "Exact MIME filter."},
                "limit": {"type": "integer", "default": 100, "minimum": 1, "maximum": 1000,
                          "description": "Page size."},
                "offset": {"type": "integer", "default": 0, "minimum": 0,
                           "description": "How many children to skip."},
                "cursor": {"type": "string",
                           "description": (
                               "The `next_cursor` of the page before: the next page starts "
                               "right after the last member it showed, and costs what the first "
                               "page does however deep it is. Not with `offset`."
                           )},
                "state": {"type": "string", "enum": ["live", "archived"], "default": "live",
                          "description": (
                              "`live` lists the members a reader works with; `archived` lists only "
                              "the archived ones. A live listing skips archived members before any "
                              "per-member work, so archiving finished members keeps it fast."
                          )},
                "with_links": {"type": "boolean", "default": False,
                               "description": (
                                   "Give each item `links`: the typed links it holds, each "
                                   "`{relationship, id}`, leaving out any whose other end you "
                                   "may not read."
                               )},
            },
            "required": ["artifact_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_artifact",
        "title": "Create an artifact",
        "description": (
            "Store something in the lattice — a conversation, a note, a document — and get the "
            "stored artifact back, including the `id` to read it by. The creator receives an "
            "owner grant on it, so what you write here you can read and recall afterwards.\n"
            "Omit `container_id` for a top-level artifact; supply it to file the artifact inside "
            "that collection instead — the caller needs create permission on it. Either way the "
            "artifact is live and immediately recallable, and later edits through "
            "`update_artifact` stay recallable: they rewrite the live version in place.\n"
            "PASS `identity` WHEN THIS THING MAY BE STORED AGAIN — a file you will re-capture, a "
            "session you will extend, a note you will revise. It makes the write idempotent, so "
            "the second call updates the first artifact rather than leaving two copies with "
            "nothing marking which is current."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": (
                        "The body to store. A whole conversation transcript is an ordinary "
                        "value here — it is encrypted at rest and its words are what the "
                        "`query_text` terms of `recall` match against."
                    ),
                },
                "name": {"type": "string", "description": "Short human-readable label."},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Ids of group artifacts to file it in as well, one membership each: a tag "
                        "is a membership, and `recall` finds it with `tag:<group id>`. Every group "
                        "must take the caller's add, or nothing is created."
                    ),
                },
                "description": {
                    "type": "string",
                    "description": "One-line summary. Recallable through the `description:` filter.",
                },
                "content_type": {
                    "type": "string",
                    "description": (
                        "MIME label for the content, e.g. `text/markdown`. An opaque label — "
                        "Mantle resolves it to no schema — and the value the `content_type:` "
                        "(alias `type:`) recall filter selects on.\n"
                        "SUPPLY IT FOR ANYTHING THAT IS NOT A CONTAINER: omitted, this defaults to "
                        "`application/vnd.agience.collection+json`, so a stored conversation or "
                        "note comes back labelled as a COLLECTION — a thing other artifacts are "
                        "filed inside — and every `type:` filter that would have found it misses."
                    ),
                },
                "context": {
                    "type": "string",
                    "description": (
                        "Metadata beside the content, as a JSON OBJECT ENCODED IN A STRING — a "
                        "string, not an object. Its `title` and `tags` entries are what the "
                        "`title:` and `tags:` recall filters read."
                    ),
                },
                "identity": {
                    "type": "string",
                    "description": (
                        "A stable name for the THING this artifact is of — `file:/repo/README.md`, "
                        "`session:7c7bcb7b`, `decision:retry-policy`. Supplying it makes this call "
                        "IDEMPOTENT: the id is derived from the name, so storing the same thing "
                        "again updates that one artifact instead of creating a second copy, and "
                        "you never have to remember an id to update it later.\n"
                        "SUPPLY IT WHENEVER THE SAME THING WILL BE STORED MORE THAN ONCE. Without "
                        "it every write mints a new artifact, and a store holding several copies "
                        "of one document answers `recall` with whichever copy scored best — which "
                        "may be any of them, including a stale one.\n"
                        "Scoped to you: the same name from a different principal is a different "
                        "artifact.\n"
                        "VALID WITH `container_id`, AND WORTH COMBINING. Filing your artifacts in "
                        "one collection makes them share an origin root, which is the unit the "
                        "encrypted index is keyed on — so recall reads one owner instead of one "
                        "per artifact. Top-level artifacts are each their own root, which is "
                        "correct for a collection itself and expensive for a hundred notes."
                    ),
                },
                "create_key": {
                    "type": "string",
                    "pattern": "^[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}$",
                    "description": (
                        "A UUID you pick for this one create, so a retry after a timeout is safe: "
                        "a create whose key already made an artifact returns that artifact, "
                        "unchanged, and makes no second one. Scoped to you. Not with `identity` "
                        "or `source_artifact_id`."
                    ),
                },
                "container_id": {
                    "type": "string",
                    "description": (
                        "Artifact id of a collection to file this inside. Omit for a top-level "
                        "artifact."
                    ),
                },
                "source_artifact_id": {
                    "type": "string",
                    "description": (
                        "Link this existing artifact into `container_id` instead of writing a new "
                        "one. The result is the linked artifact; nothing is created."
                    ),
                },
                "relationship": {
                    "type": "string", "pattern": r"^[A-Za-z0-9_.:-]{1,64}$",
                    "description": (
                        "With `source_artifact_id`: the typed link's name, what the linked "
                        "artifact is to `container_id`. A typed link is not a member and grants "
                        "nothing."
                    ),
                },
                "vector": {
                    "type": "array", "items": {"type": "number"},
                    "description": (
                        "The semantic arm's ingress. Mantle NEVER EMBEDS, so the only way a "
                        "vector reaches the vector arm is a writer handing one over on the "
                        "write that produced the content it describes. Shape is validated "
                        "(finite, bounded dimension, non-zero norm); quality never is — that "
                        "would be a claim about someone else's model.\n"
                        "Requires `space_id`. Omit both and the artifact is lexical-only, "
                        "which is what every write did before."
                    ),
                },
                "space_id": {
                    "type": "string",
                    "description": (
                        "Names the embedding space `vector` lives in — required whenever it is "
                        "present, and it must equal the seeded AnchorSet's `model_id`. One node "
                        "serves exactly one space; a vector in any other is refused with a 400 "
                        "naming both."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "update_artifact",
        "title": "Update an artifact",
        "description": (
            "Partial update of an artifact or collection by id — only the fields you supply "
            "change, everything else is left as it was. Re-supply `vector` + `space_id` when "
            "the content the vector describes has changed: the semantic arm reindexes with "
            "the rest of the write, and omitting it leaves the old vector describing new "
            "content.\n"
            "An edit rewrites the live version in place, so `recall` finds the new content "
            "with no further step."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "name": {"type": "string", "description": "Short human-readable label."},
                "description": {
                    "type": "string",
                    "description": "One-line summary. Recallable through the `description:` filter.",
                },
                "content": {
                    "type": "string",
                    "description": "Replacement body. Re-indexed the same way a create is.",
                },
                "content_type": {
                    "type": "string",
                    "description": "MIME label. See `create_artifact` for what an omission vs. an explicit value means.",
                },
                "state": {
                    "type": "string", "enum": ["live", "archived", "committed"],
                    "description": (
                        "New lifecycle state: `\"archived\"` to retire an artifact, `\"live\"` "
                        "to restore one. `\"committed\"` is a deprecated alias of `\"live\"`. "
                        "Not the `state` argument `recall` takes — this one is written, that one "
                        "is read."
                    ),
                },
                "context": {
                    "type": "string",
                    "description": (
                        "Metadata beside the content, as a JSON OBJECT ENCODED IN A STRING — "
                        "same shape as `create_artifact`'s `context`. Immutable fields the "
                        "schema protects are silently dropped from this update rather than "
                        "refused."
                    ),
                },
                "vector": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Replacement embedding. Requires `space_id` alongside it.",
                },
                "space_id": {"type": "string"},
                "if_match": {
                    "type": "string",
                    "description": (
                        "Write only if the artifact is still at this `version` (from "
                        "`get_artifact` or an earlier update), else the call fails 412 naming "
                        "the current version and nothing is written. Of two writers holding "
                        "one version, exactly one wins. `*` matches any stored artifact."
                    ),
                },
            },
            "required": ["artifact_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "claim_next",
        "title": "Claim the next item of a collection's queue",
        "description": (
            "Take the top pending item of a collection that you may work (highest `priority`, "
            "then oldest) and hold it under a lease. Needs update on the collection; an item "
            "whose `operator` names a Role artifact needs a grant on the collection named for "
            "that Role. Returns `{artifact, lease}`, or `{\"claimed\": null}` when there is no "
            "item for you. Of concurrent claimers exactly one takes each item. Renew with "
            "`renew_lease` every `lease.renew_every_s` seconds; a lease that ends puts the item "
            "back on the queue."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"collection_id": {"type": "string"}, "runtime": {"type": "string", "description": "Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it."}},
            "required": ["collection_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "renew_lease",
        "title": "Renew your lease on a claimed item",
        "description": (
            "Move your lease on an item you claimed forward. Fails 409 when you no longer hold "
            "it: the lease lapsed, and the item may now be someone else's."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}, "runtime": {"type": "string", "description": "Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it."}},
            "required": ["artifact_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "release_claim",
        "title": "Give a claimed item back to its queue",
        "description": (
            "Return an item you hold to `pending`, so the next claim may take it. Fails 409 when "
            "you do not hold it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}, "runtime": {"type": "string", "description": "Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it."}},
            "required": ["artifact_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "settle_claim",
        "title": "Finish a claimed item: done, or failed back to its queue",
        "description": (
            "Finish an item you hold, inside its lease. `done` marks it done and keeps `result` on "
            "it; `failed` returns it to `pending`, claimable again after `retry_after_s` seconds, "
            "and keeps `result` as its `last_error`. Fails 409 when you do not hold it or its "
            "lease ran out. A handler may run again for the same item (delivery is at least "
            "once), so make its effects idempotent per item id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "outcome": {"type": "string", "enum": ["done", "failed"]},
                "result": {},
                "retry_after_s": {"type": "number", "minimum": 0},
                "runtime": {"type": "string", "description": "Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it."},
            },
            "required": ["artifact_id", "outcome"],
            "additionalProperties": False,
        },
    },
    {
        "name": "delete_artifact",
        "title": "Delete an artifact",
        "description": (
            "Delete an artifact or collection by id. There is no undo: its content, every "
            "earlier version, its links and its search entries are erased (content another "
            "artifact shares is kept). The answer counts what was destroyed and kept.\n"
            "If this is a collection with members, they are DETACHED by default — evicted from "
            "it, not destroyed — so nothing under it is lost unless you say so. Set `cascade: "
            "true` to actually delete them too: a member reachable only through this collection "
            "is destroyed outright (its search index and content dropped with it); one still "
            "reachable through another collection is evicted from this one only."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "cascade": {
                    "type": "boolean", "default": False,
                    "description": (
                        "true to also delete a collection's members instead of just detaching "
                        "them. Ignored when the target has no members."
                    ),
                },
            },
            "required": ["artifact_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_links",
        "title": "List an artifact's typed links",
        "description": (
            "The typed links at an artifact: `out` the links it holds, `in` the links that point "
            "at it, `both` (the default) the two. Each item is the artifact at the other end, "
            "with `relationship` and `direction`. Only what you may read is listed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "direction": {"type": "string", "enum": ["in", "out", "both"], "default": "both"},
                "relationship": {"type": "string", "pattern": r"^(\*|[A-Za-z0-9_.:-]{1,64})$",
                                 "description": "Only links with this name (and its `name.` "
                                                "sub-names), or `*` for every link."},
                "limit": {"type": "integer", "default": 100, "minimum": 1, "maximum": 1000},
                "offset": {"type": "integer", "default": 0, "minimum": 0},
            },
            "required": ["artifact_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "remove_links",
        "title": "Remove an artifact's typed links",
        "description": (
            "Remove the typed links the artifact holds with this relationship (and its `name.` "
            "sub-names). No member is detached and nothing linked is archived. Needs evict on "
            "the artifact."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "relationship": {"type": "string", "pattern": r"^[A-Za-z0-9_.:-]{1,64}$"},
            },
            "required": ["artifact_id", "relationship"],
            "additionalProperties": False,
        },
    },
    {
        "name": "recall",
        "title": "Recall artifacts",
        "description": (
            "Find artifacts by what they say, ordered and hydrated — the way to get something "
            "back once it is stored. Not `list_artifacts`, which pages the visible set in id "
            "order and matches on nothing.\n"
            "THE TEXT ARGUMENT IS `query_text`. There is no `query` argument, and a call that "
            "sends one has stated no query at all.\n"
            "Each hit carries `id`, `root_id`, `version_id`, `collection_id`, `title`, "
            "`description`, `content` (the densest spans of the artifact, not a prefix — "
            "length is not fixed and depends on how much of the document actually carries "
            "signal), `highlights` (those same dense spans individually, under the key "
            "`content`), `tags` and a `score`; the "
            "response also carries `total`, `applied_filters` (what actually narrowed it) and "
            "`ordering`. READ `ordering` TO KNOW WHAT `score` MEANS: `coverage` — the usual "
            "answer — makes it the integer count of distinct query stems that hit carries, "
            "which is a count and not a relevance measure, comparable between the hits of one "
            "response and across no two; `semantic` makes it a cosine; `reach` makes it how "
            "far that hit reaches toward what the query is ABOUT, in spreads above what a "
            "hit of its size would reach by nothing (bigger is better; negative is a reading, "
            "not an absence) — and `reach` is the one ordering that CUTS, so `total` counts "
            "what survived the cut rather than every match; `recency` makes it null. "
            "Only artifacts the caller's grants reach are searched, so an empty result means "
            "'nothing you may see matched', never 'nothing exists'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_text": {
                    "type": "string",
                    "description": (
                        "What to look for. The terms NARROW: an artifact must carry them to come "
                        "back. `+term` requires one, `!term` excludes one, `=\"a phrase\"` takes "
                        "it whole.\n"
                        "`field:value` narrows before retrieval, and ONLY FOR THESE TEN FIELDS: "
                        "`id`, `root_id`, `collection_id`, `content_type` (alias `type`), "
                        "`owner_id`, `title`, `description`, `tags` (alias `tag`), `created_at`, "
                        "`updated_at`. ANY OTHER WORD BEFORE A COLON IS AN ORDINARY SEARCH TERM "
                        "— `titel:foo`, `https://example.com` and `16:9` all search for that "
                        "text — so a misspelt field name narrows nothing and comes back empty "
                        "rather than as an error. Check that list first when a `field:value` "
                        "query finds nothing.\n"
                        "Operators: `field:value` (case-insensitive, and `a,b` is any-of), "
                        "`field:=\"Exact Value\"` (case-sensitive, taken whole), "
                        "`!field:value`, and `field:>value` / `field:<value` on `created_at` and "
                        "`updated_at` only. Filters conjoin. A known field carrying an operator "
                        "it cannot take is refused by name, as is `state:` (send the `state` "
                        "argument) and `content:` (encrypted at rest — search for the words "
                        "instead). A query of nothing but filters lists what they name, newest "
                        "first, with no score. `owner_id:me` keeps what the caller made, leaving "
                        "out what the platform seeded and others shared."
                    ),
                },
                "with_links": {
                    "type": "boolean", "default": False,
                    "description": (
                        "Give each hit `links`: the typed links its artifact holds, each "
                        "`{relationship, id}` (such as `attended_by`, `from`, `tracks`). An end "
                        "you may not read is left out."
                    ),
                },
                "candidates": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Return the RAW narrowed candidate set instead of an ordered, cut page. "
                        "Same authorization, same light cone, same narrowing — what is skipped is "
                        "the server's ordering and its cut.\n"
                        "USE THIS WHEN YOU HAVE A BETTER FRAME THAN THE SERVER DOES. A caller "
                        "holding the query's embedding can rank the candidates itself and decide "
                        "how many to keep by reading their own features; the server, ranking "
                        "inside one request, must decide that from scores alone. Measured on "
                        "71/dev: the server's cut returned ONE hit for a query whose answer sat "
                        "at rank #2 of the same candidate set.\n"
                        "The default stays false because a caller with no ranker of its own is "
                        "better served by an answer than by a pile."
                    ),
                },
                "state": {
                    "type": "string", "enum": ["live", "archived", "committed", "draft"],
                    "default": "live",
                    "description": (
                        "Which index segment to search. Each artifact state is its own "
                        "separately keyed tree, so this selects the corpus rather than filtering "
                        "one. Creates and edits write `live`; `archived` holds retired and "
                        "superseded versions. `committed` and `draft` are deprecated aliases of "
                        "`live`."
                    ),
                },
                "sort": {
                    "type": "string", "enum": ["relevance", "recency", "fused"],
                    "default": "relevance",
                    "description": (
                        "What order to ask for. `recency` is most-recently-updated first. "
                        "`fused` ranks by both the query's terms and its `vector` (reciprocal "
                        "rank fusion) and needs both; a hit near the vector can come back without "
                        "the terms, and each hit says its `rank_lexical` and `rank_vector`. "
                        "`relevance` asks for the best this recall can produce and cannot "
                        "promise one — `ordering` on the response reports what happened."
                    ),
                },
                "size": {"type": "integer", "default": 20, "minimum": 1,
                         "description": "Page size."},
                "from": {"type": "integer", "default": 0, "minimum": 0,
                         "description": "How many matching artifacts to skip."},
                "vector": {
                    "type": "array", "items": {"type": "number"},
                    "description": (
                        "The query's vector — the reader's half of the semantic arm, and the "
                        "exact counterpart of `vector` on `create_artifact`: a writer supplies "
                        "the vector of what it stores, a reader supplies the vector of what it "
                        "is looking for. Mantle embeds neither.\n"
                        "It ACCOMPANIES `query_text` rather than replacing it — the lexical arm "
                        "reads the text, the semantic arm reads this, and each contributes what "
                        "it found. Sent alone it is a kNN recall.\n"
                        "Requires `space_id`. Answered with `ordering: \"semantic\"` and a "
                        "cosine per hit, or a 400 naming both spaces when this node ranks in a "
                        "different one."
                    ),
                },
                "space_id": {
                    "type": "string",
                    "description": (
                        "Names the embedding space `vector` lives in. Required alongside it, "
                        "because two vectors are comparable only within a named space and "
                        "Mantle cannot infer one from the numbers. Must equal the seeded "
                        "AnchorSet's `model_id`."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_grants",
        "title": "List the grants on a resource",
        "description": (
            "Every grant on an artifact or collection: user, group, invite and key grants, active "
            "or revoked, each with its grantee and its actions. Needs admin on the resource (its "
            "creator holds it)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"resource_id": {"type": "string"}},
            "required": ["resource_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "issue_grant",
        "title": "Grant access to a resource",
        "description": (
            "Grant a person, a provider group or an invite access to an artifact or collection. "
            "A user or group grant needs admin on the resource and is narrowed to what you hold; "
            "an invite needs share or admin and answers with its claim link. Name the actions "
            "with `role` (see GET /grants/roles) or the `can_*` flags. The grantee reaches the "
            "resource from the next check on."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "resource_id": {"type": "string"},
                "grantee_type": {"type": "string", "enum": ["user", "group", "invite"],
                                 "default": "user"},
                "grantee_id": {"type": "string",
                               "description": "The user id, or the provider group's name. "
                                              "Omitted for an invite."},
                "group_authority": {"type": "string",
                                    "description": "A group's issuer tenant; yours when omitted."},
                "role": {"type": "string"},
                "can_create": {"type": "boolean"}, "can_read": {"type": "boolean"},
                "can_update": {"type": "boolean"}, "can_delete": {"type": "boolean"},
                "can_invoke": {"type": "boolean"}, "can_add": {"type": "boolean"},
                "can_share": {"type": "boolean"}, "can_admin": {"type": "boolean"},
                "target_entity": {"type": "string",
                                  "description": "An invite's target, such as an email address."},
                "target_entity_type": {"type": "string"},
                "max_claims": {"type": "integer", "minimum": 1},
                "expires_at": {"type": "string", "description": "ISO 8601; never when omitted."},
                "name": {"type": "string"},
                "notes": {"type": "string"},
                "message": {"type": "string", "description": "An invite mail's note, at most "
                                                            "500 characters."},
            },
            "required": ["resource_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "revoke_grant",
        "title": "Revoke a grant",
        "description": (
            "Revoke a grant, grant key or bundle member by id. Needs admin on its resource, or "
            "only that you made it for a pending invite. The grantee loses the access from the "
            "next check on."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"grant_id": {"type": "string"}},
            "required": ["grant_id"],
            "additionalProperties": False,
        },
    },
]

_TOOLS_BY_NAME = {t["name"]: t for t in TOOLS}


#: The tools that answer with grants, not artifacts: their calls are observed with no hits.
_GRANT_TOOLS = frozenset({"list_grants", "issue_grant", "revoke_grant"})

#: The tools that answer from the person's whole reach rather than by id.
_WHOLE_REACH_TOOLS = frozenset({"list_artifacts", "recall"})


async def _call_tool(name: str, args: Dict[str, Any], *, auth: AuthContext,
                     store_db: Database, request: Request) -> Any:
    """Dispatch a tool call into the REST handler that owns it.

    Note every branch passes `auth` straight through. That is the whole point: the light-cone sees
    the same principal it would have seen over HTTP, so a caller cannot reach anything through MCP
    that they could not reach through the API.

    This router issues no store read of its own: dispatching into the REST handler inherits that
    handler's thread offload along with its authorization. A tool that read the store directly here
    would lose both at once. What the router does itself (encoding the answer, the observation,
    rendering the response) runs in `_answer` and `_respond`, off the event loop.
    """
    if name in _WHOLE_REACH_TOOLS and job_reach_of(auth) is not None:
        # Listing and recall answer from the person's whole reach, not from a credential's
        # (`dependencies.JOB_REACH_ROUTES`); a held credential addresses what it reaches by id.
        raise HTTPException(status_code=403, detail=f"{name} answers from the person's whole "
                            "reach; this credential reaches only the items it was granted")
    if name == "list_artifacts":
        return await artifacts.list_visible(
            content_type=args.get("content_type"),
            action=args.get("action", "read"),
            sort=args.get("sort"),
            limit=int(args.get("limit", 100)),
            offset=int(args.get("offset", 0)),
            auth=auth,
            store_db=store_db,
        )
    if name == "get_artifact":
        # MCP carries no headers, so the `ETag` the handler sets rides in the result as `version`.
        response = Response()
        body = await artifacts.read_artifact(
            artifact_id=args["artifact_id"], response=response, auth=auth, store_db=store_db,
        )
        return _with_version(body, response)
    if name == "get_children":
        return await artifacts.list_children(
            artifact_id=args["artifact_id"], request=request,
            content_type=args.get("content_type"), workspace_id=None,
            state="archived" if args.get("state") == "archived" else "live",
            limit=int(args.get("limit", 100)), offset=int(args.get("offset", 0)),
            cursor=args.get("cursor") if isinstance(args.get("cursor"), str) else None,
            links=None, with_links=args.get("with_links") is True, auth=auth, store_db=store_db,
        )
    if name == "list_links":
        return await artifacts.list_links(
            artifact_id=args["artifact_id"], direction=args.get("direction", "both"),
            relationship=args.get("relationship"),
            limit=int(args.get("limit", 100)), offset=int(args.get("offset", 0)),
            store_db=store_db, auth=auth,
        )
    if name == "remove_links":
        return await artifacts.remove_links(
            artifact_id=args["artifact_id"], relationship=args["relationship"],
            auth=auth, store_db=store_db,
        )
    if name == "create_artifact":
        # The arguments are the REST body. `CreateArtifactRequest` is what validates them, one
        # frame down, exactly as it does for a POST — so there is no MCP-side shaping to drift
        # from the API's, and the self-grant, the index enqueue, the event and the state default
        # are the ones `workspace_service` applies to every write.
        #
        # This call bypasses FastAPI entirely and hands the handler its argument directly, so it
        # must track the handler's signature by hand: passing a raw dict where the handler expects
        # `CreateArtifactRequest` (matching `update_artifact` and `recall` two calls below) raises
        # a `TypeError` at call time rather than a type error at import time — this seam has
        # broken that way twice.
        #: `response=` is a throwaway, and it must be passed. The handler lowers its status to
        #: 200 when the write turned out not to create anything/C7) by writing to the
        #: `Response` FastAPI injects. MCP carries no HTTP status, so the object is discarded here
        #: — but the parameter is required, and omitting it is a `TypeError` at call time, not a
        #: type error at import time.
        return await artifacts.create_artifact(
            request=request, response=Response(),
            body=artifacts.CreateArtifactRequest(**dict(args)),
            auth=auth, store_db=store_db,
        )
    if name == "update_artifact":
        # Same split as the REST body: `artifact_id` is a path parameter over HTTP, so it comes
        # out of `args` before what remains is validated as the request model, exactly as
        # FastAPI's own path/body split does for `PATCH /artifacts/{artifact_id}`.
        # `if_match` is the `If-Match` header over HTTP, so it comes out of `args` the same way.
        rest = dict(args)
        artifact_id = rest.pop("artifact_id")
        if_match = rest.pop("if_match", None)
        response = Response()
        body = await artifacts.update_artifact(
            artifact_id=artifact_id,
            body=artifacts.UpdateArtifactRequest(**rest),
            response=response, auth=auth, store_db=store_db, if_match=if_match,
        )
        return _with_version(body, response)
    if name == "claim_next":
        # MCP carries no status, so "nothing to take" (204 over HTTP) is said in the result.
        response = Response()
        body = await artifacts.claim_next(
            artifact_id=args["collection_id"], response=response, auth=auth, store_db=store_db,
            runtime=args.get("runtime"),
        )
        if isinstance(body, Response):
            return {"claimed": None}
        return _with_version(body, response)
    if name == "renew_lease":
        return await artifacts.renew_lease(
            artifact_id=args["artifact_id"], auth=auth, store_db=store_db,
            runtime=args.get("runtime"),
        )
    if name == "release_claim":
        response = Response()
        body = await artifacts.release_claim(
            artifact_id=args["artifact_id"], response=response, auth=auth, store_db=store_db,
            runtime=args.get("runtime"),
        )
        return _with_version(body, response)
    if name == "settle_claim":
        response = Response()
        body = await artifacts.settle_claim(
            artifact_id=args["artifact_id"],
            body=artifacts.QueueSettle(outcome=args["outcome"], result=args.get("result"),
                                       retry_after_s=args.get("retry_after_s")),
            response=response, auth=auth, store_db=store_db, runtime=args.get("runtime"),
        )
        return _with_version(body, response)
    if name == "delete_artifact":
        return await artifacts.delete_artifact(
            artifact_id=args["artifact_id"], cascade=bool(args.get("cascade", False)),
            auth=auth, store_db=store_db,
        )
    if name == "list_grants":
        return await grants.list_grants_endpoint(
            resource_id=args["resource_id"], auth=auth, store_db=store_db)
    if name == "issue_grant":
        return await grants.create_grant_endpoint(
            body=grants.CreateGrantRequest(**args), auth=auth, store_db=store_db)
    if name == "revoke_grant":
        return await grants.revoke_grant(grant_id=args["grant_id"], auth=auth, store_db=store_db)
    if name == "recall":
        # Same request model FastAPI builds from the POST body, so `query_text` vs `query`,
        # the `from` alias and the unknown-fields-are-ignored rule all resolve identically —
        # and the handler beyond it is the one that builds the accessor, which is where the
        # field filters, `applied_filters`, the coverage `ordering` and the 503 live.
        return await artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(**args), auth=auth, store_db=store_db,
        )
    raise KeyError(name)


def _with_version(body: Any, response: Response) -> Any:
    """The result with the `ETag` the handler set, as `version`."""
    tag = response.headers.get("ETag")
    if tag and isinstance(body, dict):
        body = {**body, "version": tag}
    return body


# ── the endpoint ──────────────────────────────────────────────────────────────────────────────
async def _dispatch(msg: Dict[str, Any], *, auth: AuthContext, store_db: Database,
                    request: Request) -> Optional[Dict[str, Any]]:
    """Handle one JSON-RPC message. Returns None for notifications (nothing may be sent back).

    A batch element need not be an object: `[1, 2]` is well-formed JSON and a well-formed array,
    so a non-object element can reach here, and `msg.get` on it would raise `AttributeError` — a
    500 for a request the server understood well enough to reject.
    """
    if not isinstance(msg, dict):
        return _error(None, INVALID_REQUEST, "each message must be an object")
    if msg.get("jsonrpc") != "2.0":
        return _error(msg.get("id"), INVALID_REQUEST, "jsonrpc must be '2.0'")

    method = msg.get("method")
    req_id = msg.get("id")
    is_notification = "id" not in msg

    if is_notification:
        # `notifications/initialized` and friends are acknowledgements. Silence is the protocol.
        return None

    if method == "initialize":
        return _result(req_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
            "instructions": (
                "Agience Mantle is an encrypted artifact lattice. Every result is filtered by the "
                "caller's grants, so an empty list means 'nothing you may see', not 'nothing exists'. "
                "Write with `create_artifact`, change it with `update_artifact`, remove it with "
                "`delete_artifact`, and find it again with `recall` — `list_artifacts` pages "
                "what is visible and matches on nothing. A collection is an artifact like any "
                "other, so the same five tools cover it too."
            ),
        })

    if method == "ping":
        return _result(req_id, {})

    if method == "tools/list":
        return _result(req_id, {"tools": TOOLS})

    if method == "tools/call":
        # `params` and `arguments` are caller-supplied JSON and need not be objects: an unchecked
        # `params.get(...)` on a string raises `AttributeError` out of the handler and becomes a
        # 500, and a non-object `arguments` reaching `_call_tool` surfaces "AttributeError: 'str'
        # object has no attribute 'get'" to the model as though the tool had failed. Reproduced
        # 2026-08-17 for four shapes; a 500 on a malformed request tells a client the server broke,
        # when the truth is the message did.
        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _error(req_id, INVALID_PARAMS, "params must be an object")
        name = params.get("name")
        if name not in _TOOLS_BY_NAME:
            return _error(req_id, INVALID_PARAMS, f"unknown tool {name!r}")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _error(req_id, INVALID_PARAMS,
                          f"arguments must be an object for {name}")
        violation = _schema_violation(name, args)
        if violation is not None:
            return _error(req_id, INVALID_PARAMS, violation)
        try:
            data = await _call_tool(name, args,
                                    auth=auth, store_db=store_db, request=request)
        except KeyError as e:                       # a required argument was absent
            return _error(req_id, INVALID_PARAMS, f"missing argument: {e}")
        except ValidationError as e:                # an argument the request model refuses
            return _error(req_id, INVALID_PARAMS, f"invalid arguments for {name}: {e}")
        except HTTPException as e:
            # The API's own refusal, carried word for word. Those messages were written to name
            # a remedy — which field to send instead of `state:`, which operator a field cannot
            # take, that a node's AnchorSet is unprovisioned — and an MCP client puts a tool
            # error in front of the model, which is the one reader that can act on it. Restating
            # them here would spend that turn saying less. The status rides along because 400
            # ("fix the request") and 503 ("this node is not configured for that") ask the caller
            # for different things.
            logger.info("mcp tool %s refused: %s %s", name, e.status_code, e.detail)
            detail = e.detail
            extra: Dict[str, Any] = {}
            if isinstance(detail, dict):
                # A 412 carries the artifact as it now is; the model gets it as structured
                # content beside the message, not flattened into the text.
                if "current" in detail:
                    extra["structuredContent"] = {"current": detail["current"]}
                detail = detail.get("message", "")
            text = f"{e.status_code}: {detail}"
            current = (e.headers or {}).get("ETag")
            if e.status_code == 412 and current:
                text += f" Current version: {current}"
            return _result(req_id, {
                "content": [{"type": "text", "text": text}],
                **extra,
                "isError": True,
            })
        except Exception as e:                      # noqa: BLE001 - surfaced as a TOOL error, below
            logger.info("mcp tool %s failed: %s", name, e)
            return _result(req_id, {
                "content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                "isError": True,
            })
        return _result(req_id, await offload_sync(_answer, name, args, data, auth=auth,
                                                  store_db=store_db))

    return _error(req_id, METHOD_NOT_FOUND, f"unknown method {method!r}")


def _answer(name: str, args: Dict[str, Any], data: Any, *, auth: AuthContext,
            store_db: Database) -> Dict[str, Any]:
    """A tool's answer as its MCP result, with the call observed.

    It runs in a worker thread (`offload_sync`), on the bulk lane: encoding a page of up to 1000
    rows twice and writing the observation held the event loop, and every other request on the
    process, for the whole of it. Items are encoded one at a time so the thread gives way
    to interactive calls between them."""
    data = _jsonable(data)
    # The observation is recorded here, the one place every tool meets.
    # Every tool reaches its answer through `_call_tool` and leaves through `_answer`, so one
    # emit is complete coverage of the MCP surface by construction — the same argument the
    # change feed makes for `db.doc_boundary.emit_artifact_change`. Per-tool emits would be
    # a place per tool to forget, and `tests/test_observation_events.py` asserts this one covers
    # them all rather than trusting that it does.
    #
    # AFTER `_jsonable`, not before: the observation should describe what the caller was
    # actually handed, and that is this shape. It is also why the refusal paths in `_dispatch` do
    # not reach here — a refused tool call produced no answer to describe, and the refusal is
    # already the audited event on the access path.
    _observe(name, args, data, auth=auth, store_db=store_db)
    return {
        "content": [{"type": "text", "text": _as_text(data)}],
        "structuredContent": data if isinstance(data, dict) else {"result": data},
    }


#: The argument each tool carries its question in. Only `recall` has one — the others are
#: addressed by id — and an absent entry means "this tool asked no question", not "look harder".
_QUERY_ARG = {"recall": "query_text"}


def _schema_violation(name: str, args: Dict[str, Any]) -> Optional[str]:
    """Why *args* does not satisfy the tool's declared `inputSchema`, or ``None``.

    `additionalProperties: false` is enforced here rather than merely declared. Every tool schema
    declares it, and unread it lets a misspelled argument be dropped so the tool runs without it.
    The resulting failure is never about the typo: `recall` with `query` instead of
    `query_text` reached the handler with no query at all and came back "query_text or vector is
    required" — a true statement about a request the caller thought they had made.

    An agent is the only reader of these messages and the only thing that can act on one. Naming
    the key it got wrong, beside the keys that exist, is the difference between one corrected
    call and a retry loop.

    Deliberately NOT a JSON Schema implementation. It reads the assertions the schemas actually
    make: `required`, `additionalProperties: false`, and the bounds a property declares
    (`minimum`, `maximum`, `enum`, `pattern`, `minLength`, `maxLength`, `minItems`, `maxItems`,
    see `_bound_violation`). The bounds are read here, once for every tool, because a list tool
    passes its page straight to the handler with no request model to refuse it, and a schema that
    declares a bound no one reads tells the agent a limit the node does not keep. Types are
    otherwise left to the request models one frame down, which already refuse them with a
    message written for a human and reused verbatim.
    """
    schema = (_TOOLS_BY_NAME.get(name) or {}).get("inputSchema") or {}
    declared = schema.get("properties") or {}
    missing = [k for k in (schema.get("required") or []) if k not in args]
    if missing:
        return "missing required argument(s) %s for %s" % (", ".join(sorted(missing)), name)
    if schema.get("additionalProperties") is False:
        unknown = sorted(k for k in args if k not in declared)
        if unknown:
            return (
                "unknown argument(s) %s for %s; it accepts %s"
                % (", ".join(unknown), name, ", ".join(sorted(declared)) or "no arguments")
            )
    for key in sorted(args):
        prop = declared.get(key)
        if isinstance(prop, dict):
            why = _bound_violation(prop, args[key])
            if why is not None:
                return "argument %s for %s %s" % (key, name, why)
    return None


_BOUNDS = ("minimum", "maximum", "enum", "pattern", "minLength", "maxLength", "minItems",
           "maxItems")


def _bound_violation(prop: Dict[str, Any], value: Any) -> Optional[str]:
    """Why *value* breaks a bound *prop* declares, or ``None``.

    Only a property that declares a bound is read. A number is taken as the handler takes it
    (`int("5")` is 5), so a value the handler would accept is judged by the value it would use.
    A `null` is the argument left out, which the handler reads as its default.
    """
    if value is None or not any(b in prop for b in _BOUNDS):
        return None
    kind = prop.get("type")
    if kind in ("integer", "number"):
        if isinstance(value, bool):
            return "must be a number"
        try:
            number = float(value) if kind == "number" else int(value)
        except (TypeError, ValueError):
            return "must be %s" % ("a number" if kind == "number" else "an integer")
        if kind == "integer" and isinstance(value, float) and not value.is_integer():
            return "must be an integer"
        if "minimum" in prop and number < prop["minimum"]:
            return "must be at least %s; got %s" % (prop["minimum"], value)
        if "maximum" in prop and number > prop["maximum"]:
            return "must be at most %s; got %s" % (prop["maximum"], value)
    if "enum" in prop and value not in prop["enum"]:
        return "must be one of %s; got %r" % (", ".join(map(str, prop["enum"])), value)
    if isinstance(value, str):
        if "pattern" in prop and re.search(prop["pattern"], value) is None:
            return "must match %s; got %r" % (prop["pattern"], value)
        if "minLength" in prop and len(value) < prop["minLength"]:
            return "must be at least %s characters" % prop["minLength"]
        if "maxLength" in prop and len(value) > prop["maxLength"]:
            return "must be at most %s characters" % prop["maxLength"]
    elif "pattern" in prop and kind == "string":
        return "must be a string"
    if isinstance(value, list):
        if "minItems" in prop and len(value) < prop["minItems"]:
            return "must hold at least %s items" % prop["minItems"]
        if "maxItems" in prop and len(value) > prop["maxItems"]:
            return "must hold at most %s items" % prop["maxItems"]
    return None


def _results_of(data: Any) -> Any:
    """The artifacts a tool answered with, out of that tool's own response shape.

    Four shapes, because the tools genuinely have four: a recall envelope (`hits`), a list
    envelope (`result`), a bare list, and a single artifact. Anything else contributes no
    descriptors rather than guessing — an observation that names the wrong artifacts is worse than
    one that names none.
    """
    if isinstance(data, dict):
        for key in ("hits", "result", "artifacts"):
            inner = data.get(key)
            if isinstance(inner, list):
                return inner
        if data.get("id"):
            return [data]
        return ()
    if isinstance(data, list):
        return data
    return ()


def _observe(name: str, args: Dict[str, Any], data: Any, *, auth: AuthContext,
             store_db: Database) -> None:
    """Record one tool call as an observation. Best-effort by construction — see
    `events.observation.record_observation`, which swallows everything."""
    from mantle.events import observation

    query_arg = _QUERY_ARG.get(name)
    observation.record_observation(
        store_db=store_db,
        # A key acts on its own behalf, not its issuer's — the same subject choice
        # `services/dependencies` makes when it fills the audit context, and for the same reason:
        # attributing a detached credential's reads to the person who minted it would make the log
        # say someone did something they did not do.
        principal_id=getattr(auth, "user_id", None) or getattr(auth, "principal_id", None),
        tool=name,
        query_text=args.get(query_arg) if query_arg else None,
        hits=() if name in _GRANT_TOOLS else _results_of(data),
        # Which machine looked. `principal_id` above is whose authority it looked with; for an
        # `mcp_client` those are different, and this column is the whole of what makes "which
        # agent" answerable.
        actor=getattr(auth, "actor", None),
        via=getattr(auth, "principal_type", None),
    )


def _jsonable(data: Any) -> Any:
    """Serialize a handler's return value the way its REST route would.

    A handler may hand back a pydantic model rather than a dict — `recall_artifacts` returns
    `ArtifactRecallResponse`, whose own serializer is what spells `from_` as `from` — and on the
    REST path FastAPI is what turns that into a body. Running FastAPI's own encoder here is why
    a tool result IS the JSON a client would have received over HTTP, field for field, instead
    of a second shape maintained beside it.

    A page's `items` are encoded one at a time, with a bulk-lane checkpoint before each, so a
    1000-row page gives way to interactive calls as it goes; the encoding of a dict is the encoding
    of each of its values, so the result is the same.
    """
    from fastapi.encoders import jsonable_encoder
    from mantle.services import thread_lanes

    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return jsonable_encoder(data)
    encoded = []
    for item in items:
        thread_lanes.checkpoint()
        encoded.append(jsonable_encoder(item))
    return {jsonable_encoder(k): encoded if k == "items" else jsonable_encoder(v)
            for k, v in data.items()}


def _as_text(data: Any) -> str:
    import json
    return json.dumps(data, indent=2, default=str)


async def _respond(body: Any, headers: Dict[str, str]) -> Response:
    """The JSON-RPC answer as a response, rendered in a worker thread: a page of up to 1000 rows
    is a large body, and rendering it on the event loop holds every other request."""
    return await offload_sync(JSONResponse, body, headers=headers)


@mcp_router.post(
    "",
    summary="MCP JSON-RPC endpoint",
    description=(
        "Streamable HTTP transport. Accepts one JSON-RPC 2.0 message or a batch; a batch of "
        "nothing but notifications answers 202 with no body. Every tool dispatches into the "
        "REST handler that owns it, with the caller's own principal, so MCP reaches nothing "
        "the API would not."
    ),
    #: The two answers besides `200`, declared 2026-08-26's scope, applied
    #: where the ratchet said it had not been).
    #:
    #: And the error codes stop there, deliberately. This is JSON-RPC: a tool that fails
    #: answers **200** carrying an error object, not an HTTP error — so the usual sweep of "what
    #: can the handler raise" would document codes this transport never uses and hide the ones it
    #: does. The two below are the transport's own, raised before any message is dispatched.
    responses={
        200: {"model": JsonRpcResponse,
              "description":
              "A JSON-RPC response envelope. A failing tool arrives here rather than in the 4xx: "
              "`error` is set and `result` is absent, because the transport succeeded even though "
              "the call did not."},
        202: {"description":
              "Accepted. A batch of nothing but notifications has no response to return, so the "
              "body is empty by construction rather than by omission."},
        400: {"description":
              "The envelope itself is unusable — unparseable JSON, an empty batch, or a batch of "
              "more than `MAX_BATCH` (32) messages. The body is "
              "a JSON-RPC error object. A failing tool does not arrive here: that answers `200` "
              "with an error member, which is what JSON-RPC specifies."},
    },
)
@mcp_router.post("/", include_in_schema=False)
async def mcp_post(request: Request,
                   auth: AuthContext = Depends(get_auth),
                   store_db: Database = Depends(get_store_db)) -> Response:
    """The Streamable HTTP entry point. Accepts one JSON-RPC message or a batch."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(_error(None, PARSE_ERROR, "invalid JSON"), status_code=400)

    headers = {"MCP-Protocol-Version": PROTOCOL_VERSION}

    if isinstance(body, list):
        if not body:
            return JSONResponse(_error(None, INVALID_REQUEST, "empty batch"), status_code=400)
        if len(body) > MAX_BATCH:
            return JSONResponse(
                _error(None, INVALID_REQUEST, f"batch of {len(body)} exceeds the limit of {MAX_BATCH}"),
                status_code=400,
            )
        out = [r for r in
               [await _dispatch(m, auth=auth, store_db=store_db, request=request) for m in body] if r is not None]
        # A batch of nothing but notifications gets 202 and no body — same rule as a single one.
        if not out:
            return Response(status_code=202, headers=headers)
        return await _respond(out, headers)

    if not isinstance(body, dict):
        return JSONResponse(_error(None, INVALID_REQUEST, "expected an object or array"),
                            status_code=400)

    resp = await _dispatch(body, auth=auth, store_db=store_db, request=request)
    if resp is None:
        return Response(status_code=202, headers=headers)
    return await _respond(resp, headers)


@mcp_router.get(
    "",
    summary="No server-initiated stream",
    description=(
        "405 with `Allow: POST`, which is the spec's own answer for a server that offers no "
        "GET stream. A 200 stream that never emits would leave the client waiting forever."
    ),
    #: FastAPI documents `200` by default, and this handler has exactly one `return` — `405`.
    #: `status_code=405` makes the documented default the answer the route actually gives, so a
    #: generated client carries a branch for it rather than for a success this route never sends.
    #: `responses` then carries the description a caller can act on.
    status_code=405,
    responses={
        405: {"description":
              "Always. This server originates nothing, so there is no GET stream to join, and the "
              "`Allow: POST` header names the verb that works. This is the only answer the "
              "operation gives: it is the endpoint's whole contract rather than an error "
              "condition."},
    },
)
@mcp_router.get("/", include_in_schema=False)
async def mcp_get() -> Response:
    """No server-initiated stream — see the module docstring.

    405 with `Allow` is the spec's own answer for a server that does not offer the GET stream. It
    tells the client to stop waiting, which an empty 200 stream never would.
    """
    return Response(status_code=405, headers={"Allow": "POST", "MCP-Protocol-Version": PROTOCOL_VERSION})
