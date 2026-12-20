"""Guarded state transitions and the rules that run on them, for any type that declares a workflow.

A type definition may carry a ``workflow`` block, taken whole from the nearest type in its lineage
that declares a well-formed one (as ``events`` is):

    "workflow": {
      "field": "state",
      "initial": "open",
      "states": {"open": {}, "working": {}, "test": {}, "done": {"closes": true}},
      "transitions": [
        {"from": "open", "to": "working", "guard": {"required": ["assignee"]}},
        {"from": "working", "to": "test", "guard": {"matches": {"ref": "^[0-9a-f]{7,40}$"}}},
        {"from": ["working", "test"], "to": "done", "guard": {"grant": "editor"}}
      ],
      "rules": [{"on": "closes", "wake": {"edge": "waits-on", "set": {"state": "open"}}},
                {"on": "enters", "state": "done",
                 "set": {"resolved_by": {"of": "actor"}, "resolved_at": {"of": "now"}}}]
    }

Every write goes through the store (`lattice_api.create_artifact` and `update_artifact`) or the
core (`mantle.core.service.Session`), so the API, MCP and every other surface meet the same check.
The core keeps its own ``workflow_stay`` and ``workflow_due`` rows and runs its rules on the same
sweep (`Core.fire_rules`); the ``closes`` rules run on the store path only:

- a create takes ``initial`` when it leaves the field out, and is refused a state other than it;
- an update that changes the field must be a declared transition whose guard holds on the new
  context, else it is refused (409) naming the transition and the guard;
- once a write that moves an artifact into a ``closes`` state commits, each ``closes`` rule finds
  the artifacts whose ``edge`` points to it and writes ``set`` on each, as the platform, through
  the same check (a rule's own write is held to the transitions, not to a ``grant`` or ``holder``
  guard).
  A rule's ``restore`` (``{"held_by": "waited_by"}``) gives a waiter back what it kept when it
  began waiting: each field takes its kept field's value and the kept field is cleared. A waiter
  whose kept field is empty moves to the queue's ``open`` state instead, so a rule that restores
  needs a ``queue``;
- a ``stays`` rule (``{"on": "stays", "stays": {"state": S, "seconds": N, "set": {...}}}``) writes
  ``set`` on an artifact that has been in ``S`` and unchanged for ``N`` seconds, as the platform
  and through the same check: a stall check that hands an item back is a ``stays`` rule on the
  held state whose ``set`` names the open state. Each create in ``S``, each move into it and each
  other write while in it (but a rule's own) arms a row of ``workflow_stay`` (its root, the rule,
  when it falls due) in the write's transaction, and a move out of ``S`` drops it;
  :func:`sweep_stays`, run by the queue's lease sweep (``work_queue.sweep``), writes each row that
  has fallen due and marks it fired, so it is not written again until the artifact is written or
  leaves ``S`` and comes back. When a platform type's ``stays``
  rules change, the artifacts of the type already in ``S`` are armed from that moment
  (:func:`arm_existing`), since when each one entered is not recorded.
- a ``due`` rule (``{"on": "due", "due": {"field": F, "to": S}}``) moves an artifact to ``S`` once
  the ISO time in its own field ``F`` has passed, as the platform and through the same move path
  (the transition and its guards, then the rules of the move), and clears ``F``. Each write arms
  a row of ``workflow_due`` at that time, or drops it when ``F`` is empty or not a time;
  :func:`sweep_due`, run beside the ``stays`` sweep, moves each row that has fallen due. A move
  the workflow refuses is logged, and the row dropped until ``F`` is written again.
- once a move into a state commits, each ``enters`` rule of that state with ``notify``
  (``{"of": F}``) puts one notice (``NOTICE_CT``: the artifact's id, its title and the state, never
  its content) in the Inbox of the principal its own field ``F`` names, when that principal reads
  the artifact; one who does not gets none;
- a write that moves an artifact into a state, or creates it in ``initial``, takes each ``enters``
  rule of that state's ``set`` in the same write, once its transition's guard holds. A value is
  written as it is, or is ``{"of": "actor"}``, the acting principal's id (the platform's, for a move
  a rule makes), or ``{"of": "now"}``, the time in UTC as ISO 8601. A rule's ``set`` never names
  the state field, so it changes no state and meets no further transition.

A guard is all of: ``required`` (each field non-blank), ``matches`` (each field's text matches its
pattern), ``grant`` (the acting principal holds every permission of that role on the artifact or a
collection it is in), ``holder`` (the acting principal's id is the value of that field in the
artifact's context as stored before the write, so a move only the artifact's holder may make is
not opened by a write that names a new holder, nor by holding the same grants), ``none_linked``
(``{"edge": name, "states": [...]}``: no artifact this one links to by that edge has its own
workflow's field in one of those states), ``within`` (``{"field": name, "seconds": N}``: now is at
most N seconds after the ISO time in that field of the artifact's context as stored before the
write; a missing or unparsable time fails it). The links are read from the edge index, at most
`LINKED_LIMIT` of them; past that the move is refused rather than decided on a partial list.
``content_lines`` (``[pattern, ...]``: for each pattern, some line of the artifact's text content,
as the write leaves it, matches it; content that is not text fails). ``unique`` (a field name: no
other artifact of the same type created in the same collection, in a state that is not done, holds
the same value of that field, compared trimmed and case-folded; done is the queue's ``done`` state,
or each ``closes`` state when the workflow has no queue; a blank value holds it; at most
`LINKED_LIMIT` items are read). A workflow's ``create`` (``{"guard": {...}}``) is a guard a create
must meet, checked as a transition's guard is, on the context as written.

A workspace defines a type for itself alone: a type artifact (``TYPE_DEFINITION_CONTENT_TYPE``)
created in the workspace, its context naming ``target_content_type`` and the ``definition``. Its
workflow guards the artifacts of that type created in the workspace or in a collection under it,
the nearest definition first, and nothing elsewhere. Only a person who holds admin on the workspace
writes one (`check_type_definition`). A type the platform defines, builtin or a persona's, keeps
its own definition: a workspace type for it is refused, and the platform's is always read first.
"""
from __future__ import annotations

import contextvars
import copy
import json
import logging
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from mantle.services.on_create import CreateRefused

logger = logging.getLogger(__name__)

#: The keys of a ``workflow`` block, of a transition and of a guard.
WORKFLOW_KEYS = ("field", "initial", "states", "transitions", "rules", "queue", "create")
#: The keys of a workflow's ``queue``: the state an item waits in, is held in, and is done in.
QUEUE_KEYS = ("open", "held", "done")
#: The other keys a queue may carry: ``per_holder``, the most items one holder holds at once in a
#: collection; ``order`` (``{"field": F, "values": [...]}``), the context field its items are taken
#: by, its values listed first to last; ``filter`` (``[F, ...]``), the context fields a claimer may
#: narrow a claim by; ``lease_s``, how many seconds a claim on its items lasts from its last renewal.
#: The ``order`` and ``filter`` fields stay unsealed, as the state field does: the store reads them.
QUEUE_OPTIONS = ("per_holder", "order", "filter", "lease_s")
TRANSITION_KEYS = ("from", "to", "guard", "name")
GUARD_KEYS = ("required", "matches", "grant", "holder", "none_linked", "within",
              "content_lines", "unique")
#: A field a queue orders or filters by: letters, digits, ``_`` and ``-``.
FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,79}")
#: The clock a ``within`` guard reads (a test sets its own).
_now = time.time
#: The most links a ``none_linked`` guard reads, and the most items of its type in its collection a
#: ``unique`` guard reads; past that the write is refused rather than decided on a partial list.
LINKED_LIMIT = 500
#: The events a rule can run on.
RULE_EVENTS = ("closes", "stays", "due", "enters")
#: The keys of a rule's ``wake``.
WAKE_KEYS = ("edge", "set", "restore")
#: The keys of a rule's ``stays``.
STAYS_KEYS = ("state", "seconds", "set")
#: The keys of a rule's ``due``.
DUE_KEYS = ("field", "to")
#: The most due ``stays`` rows one sweep writes; the rest wait for the next.
STAYS_LIMIT = 500
#: The keys of an ``enters`` rule, and what an ``{"of": ...}`` value in its ``set`` may be.
ENTERS_KEYS = ("on", "state", "set", "notify")
ENTERS_VALUES = ("actor", "now")
#: A notice an ``enters`` rule's ``notify`` puts in a person's Inbox.
NOTICE_CT = "application/vnd.agience.notice+json"


class TransitionRefused(CreateRefused):
    """A write the workflow refuses, answered as a 409 with the reason."""

    def __init__(self, reason: str):
        super().__init__(409, reason)
        self.reason = reason


# -- the definition --------------------------------------------------------------------------------

def _names(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value]
    return list(value) if isinstance(value, list) else []


def validate_workflow(declared: Any) -> List[str]:
    """The problems with a type's ``workflow`` block; empty when it is well formed or absent."""
    if declared is None:
        return []
    if not isinstance(declared, dict):
        return ["workflow must be an object"]
    problems: List[str] = []
    unknown = set(declared) - set(WORKFLOW_KEYS)
    if unknown:
        problems.append(f"workflow has unknown keys {', '.join(sorted(unknown))}")
    if not isinstance(declared.get("field"), str) or not declared["field"].strip():
        problems.append("workflow.field names the state field")
    states = declared.get("states")
    if not isinstance(states, dict) or not states or not all(
            isinstance(k, str) and k and isinstance(v, dict) for k, v in states.items()):
        return problems + ["workflow.states maps each state name to an object"]
    if declared.get("initial") not in states:
        problems.append("workflow.initial is one of its states")
    create = declared.get("create")
    if create is not None:
        if not isinstance(create, dict) or set(create) - {"guard"}:
            problems.append("workflow.create is {guard: {...}}")
        else:
            problems += _guard_problems("workflow.create", create.get("guard"))
    transitions = declared.get("transitions")
    if not isinstance(transitions, list) or not transitions:
        problems.append("workflow.transitions lists the allowed moves")
        transitions = []
    for i, t in enumerate(transitions):
        where = f"workflow.transitions[{i}]"
        if not isinstance(t, dict):
            problems.append(f"{where} must be an object")
            continue
        if set(t) - set(TRANSITION_KEYS):
            problems.append(f"{where} has unknown keys {', '.join(sorted(set(t) - set(TRANSITION_KEYS)))}")
        froms = _names(t.get("from"))
        if not froms or not all(f in states for f in froms):
            problems.append(f"{where}.from names states of the workflow")
        if t.get("to") not in states:
            problems.append(f"{where}.to is a state of the workflow")
        problems += _guard_problems(where, t.get("guard"))
    for i, r in enumerate(declared.get("rules") or []):
        where = f"workflow.rules[{i}]"
        if isinstance(r, dict) and r.get("on") == "stays":
            problems += _stays_problems(where, r, states)
            continue
        if isinstance(r, dict) and r.get("on") == "due":
            problems += _due_problems(where, r, states)
            continue
        if isinstance(r, dict) and r.get("on") == "enters":
            problems += _enters_problems(where, r, states, declared.get("field"))
            continue
        wake = r.get("wake") if isinstance(r, dict) else None
        if not isinstance(r, dict) or r.get("on") not in RULE_EVENTS or not isinstance(wake, dict):
            problems.append(f"{where} is {{on: closes, wake: {{edge, set}}}} or {{on: enters, state, set}}")
            continue
        if not isinstance(wake.get("edge"), str) or not wake["edge"]:
            problems.append(f"{where}.wake.edge names the edge a waiter points with")
        if not isinstance(wake.get("set"), dict) or not wake["set"]:
            problems.append(f"{where}.wake.set names the fields it writes")
        if set(wake) - set(WAKE_KEYS):
            problems.append(f"{where}.wake has unknown keys {', '.join(sorted(set(wake) - set(WAKE_KEYS)))}")
        if "restore" in wake:
            restore = wake["restore"]
            if not isinstance(restore, dict) or not restore or not all(
                    isinstance(k, str) and k and isinstance(v, str) and v and k != v
                    for k, v in restore.items()):
                problems.append(f"{where}.wake.restore maps each field to the field it was kept in")
            if not isinstance(declared.get("queue"), dict):
                problems.append(f"{where}.wake.restore needs a queue: a waiter with nothing kept "
                                "goes to its open state")
    closes_rules = [r for r in declared.get("rules") or []
                    if isinstance(r, dict) and r.get("on") == "closes"]
    if not any(v.get("closes") for v in states.values()) and closes_rules:
        problems.append("workflow.rules run on a state that closes; no state closes")
    return problems + _queue_problems(declared.get("queue"), states, transitions)


def _due_problems(where: str, rule: dict, states: dict) -> List[str]:
    """The problems with a ``due`` rule: ``{on: due, due: {field, to}}``."""
    due = rule.get("due")
    if not isinstance(due, dict) or set(rule) - {"on", "due"}:
        return [f"{where} is {{on: due, due: {{field, to}}}}"]
    problems = []
    if set(due) - set(DUE_KEYS):
        problems.append(f"{where}.due has unknown keys {', '.join(sorted(set(due) - set(DUE_KEYS)))}")
    if not isinstance(due.get("field"), str) or not due["field"]:
        problems.append(f"{where}.due.field names the field that holds the time")
    if due.get("to") not in states:
        problems.append(f"{where}.due.to is a state of the workflow")
    return problems


def _stays_problems(where: str, rule: dict, states: dict) -> List[str]:
    """The problems with a ``stays`` rule: ``{on: stays, stays: {state, seconds, set}}``."""
    stays = rule.get("stays")
    if not isinstance(stays, dict) or set(rule) - {"on", "stays"}:
        return [f"{where} is {{on: stays, stays: {{state, seconds, set}}}}"]
    problems = []
    if set(stays) - set(STAYS_KEYS):
        problems.append(f"{where}.stays has unknown keys {', '.join(sorted(set(stays) - set(STAYS_KEYS)))}")
    if stays.get("state") not in states:
        problems.append(f"{where}.stays.state is a state of the workflow")
    seconds = stays.get("seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0:
        problems.append(f"{where}.stays.seconds is a number of seconds above 0")
    if not isinstance(stays.get("set"), dict) or not stays["set"]:
        problems.append(f"{where}.stays.set names the fields it writes")
    return problems


def _enters_problems(where: str, rule: dict, states: dict, field: Any) -> List[str]:
    problems = []
    if set(rule) - set(ENTERS_KEYS):
        problems.append(f"{where} has unknown keys {', '.join(sorted(set(rule) - set(ENTERS_KEYS)))}")
    if rule.get("state") not in states:
        problems.append(f"{where}.state is a state of the workflow")
    if "notify" in rule:
        notify = rule["notify"]
        if not isinstance(notify, dict) or set(notify) != {"of"} or not isinstance(notify["of"], str) \
                or not notify["of"]:
            problems.append(f"{where}.notify is {{of: F}}, F the field naming whom it tells")
        if "set" not in rule:
            return problems
    values = rule.get("set")
    if not isinstance(values, dict) or not values or not all(isinstance(k, str) and k for k in values):
        return problems + [f"{where}.set names the fields it writes"]
    if field in values:
        problems.append(f"{where}.set does not name the state field {field}")
    for k, v in values.items():
        if isinstance(v, dict) and (set(v) != {"of"} or v["of"] not in ENTERS_VALUES):
            problems.append(f"{where}.set.{k} is a value, or {{of: actor}} or {{of: now}}")
    return problems


def _queue_problems(queue: Any, states: dict, transitions: list) -> List[str]:
    """The problems with a workflow's ``queue``. The queue moves an item open to held on a claim,
    held to open on a release, a failure or a lapse, and held to done when it is finished; each of
    those moves must be a transition of the workflow with no guard, since the queue takes it."""
    if queue is None:
        return []
    if not isinstance(queue, dict):
        return ["workflow.queue must be an object"]
    problems = []
    if set(queue) - set(QUEUE_KEYS) - set(QUEUE_OPTIONS):
        problems.append("workflow.queue has unknown keys "
                        + ", ".join(sorted(set(queue) - set(QUEUE_KEYS) - set(QUEUE_OPTIONS))))
    per = queue.get("per_holder")
    if "per_holder" in queue and (not isinstance(per, int) or isinstance(per, bool) or per < 1):
        problems.append("workflow.queue.per_holder is a whole number of at least 1")
    order = queue.get("order")
    if "order" in queue and not (isinstance(order, dict) and set(order) == {"field", "values"}
                                 and _distinct(order["values"], str, bool)
                                 and _distinct([order["field"]], str, FIELD_NAME.fullmatch)):
        problems.append("workflow.queue.order is {field, values}: a field name and its values "
                        "as text, first to last")
    if "filter" in queue and not _distinct(queue["filter"], str, FIELD_NAME.fullmatch):
        problems.append("workflow.queue.filter is a list of field names")
    lease = queue.get("lease_s")
    if "lease_s" in queue and (not isinstance(lease, (int, float)) or isinstance(lease, bool)
                               or lease <= 0):
        problems.append("workflow.queue.lease_s is a number of seconds above 0")
    for key in ("open", "held"):
        if queue.get(key) not in states:
            problems.append(f"workflow.queue.{key} is a state of the workflow")
    if "done" in queue and queue["done"] not in states:
        problems.append("workflow.queue.done is a state of the workflow")
    if len({queue.get(k) for k in QUEUE_KEYS if k in queue}) != len([k for k in QUEUE_KEYS if k in queue]):
        problems.append("workflow.queue names a different state for each of open, held and done")
    if problems:
        return problems
    moves = [(queue["open"], queue["held"]), (queue["held"], queue["open"])]
    if "done" in queue:
        moves.append((queue["held"], queue["done"]))
    for frm, to in moves:
        if not any(isinstance(t, dict) and frm in _names(t.get("from")) and t.get("to") == to
                   and not t.get("guard") for t in transitions):
            problems.append(f"workflow.queue moves {frm} to {to}, so the workflow needs that "
                            "transition with no guard")
    return problems


def _distinct(items: Any, kind: type, ok: Any) -> bool:
    """Whether ``items`` is a non-empty list of distinct values of ``kind``, each passing ``ok``."""
    return (isinstance(items, list) and bool(items)
            and all(isinstance(i, kind) and ok(i) for i in items) and len(set(items)) == len(items))


def _guard_problems(where: str, guard: Any) -> List[str]:
    if guard is None:
        return []
    if not isinstance(guard, dict):
        return [f"{where}.guard must be an object"]
    problems = []
    if set(guard) - set(GUARD_KEYS):
        problems.append(f"{where}.guard has unknown keys {', '.join(sorted(set(guard) - set(GUARD_KEYS)))}")
    req = guard.get("required")
    if req is not None and not (isinstance(req, list) and all(isinstance(f, str) and f for f in req)):
        problems.append(f"{where}.guard.required lists field names")
    matches = guard.get("matches")
    if matches is not None:
        if not isinstance(matches, dict):
            problems.append(f"{where}.guard.matches maps fields to patterns")
        else:
            for field, pattern in matches.items():
                try:
                    re.compile(pattern)
                except (re.error, TypeError):
                    problems.append(f"{where}.guard.matches.{field} is not a pattern")
    grant = guard.get("grant")
    if grant is not None and (not isinstance(grant, str) or not grant):
        problems.append(f"{where}.guard.grant names a role")
    holder = guard.get("holder")
    if holder is not None and (not isinstance(holder, str) or not holder):
        problems.append(f"{where}.guard.holder names a field")
    linked = guard.get("none_linked")
    if linked is not None and not (
            isinstance(linked, dict) and not set(linked) - {"edge", "states"}
            and isinstance(linked.get("edge"), str) and linked["edge"]
            and isinstance(linked.get("states"), list) and linked["states"]
            and all(isinstance(x, str) and x for x in linked["states"])):
        problems.append(f"{where}.guard.none_linked is {{edge: name, states: [state, ...]}}")
    within = guard.get("within")
    if within is not None and not (
            isinstance(within, dict) and set(within) == {"field", "seconds"}
            and isinstance(within["field"], str) and within["field"]
            and isinstance(within["seconds"], (int, float)) and not isinstance(within["seconds"], bool)
            and within["seconds"] >= 0):
        problems.append(f"{where}.guard.within is {{field: name, seconds: N}}")
    unique = guard.get("unique")
    if "unique" in guard and (not isinstance(unique, str) or not unique.strip()):
        problems.append(f"{where}.guard.unique names a field")
    lines = guard.get("content_lines")
    if lines is not None:
        if not isinstance(lines, list) or not lines:
            problems.append(f"{where}.guard.content_lines lists patterns")
        else:
            for pattern in lines:
                try:
                    re.compile(pattern)
                except (re.error, TypeError):
                    problems.append(f"{where}.guard.content_lines has {pattern!r}, not a pattern")
    return problems


def workflow_of(content_type: Any) -> Optional[dict]:
    """The ``workflow`` block the platform gives ``content_type``, whole from the nearest type in
    its lineage that declares a well-formed one; None for a type with none, the common case."""
    from mantle.services import type_offers as T
    ct = T._normalize(content_type)
    if not ct:
        return None
    with T._lock:
        if not T._definitions:
            return None
        for link in T._lineage(ct):
            declared = (T._definitions.get(link) or {}).get("workflow")
            if declared is not None and not validate_workflow(declared):
                return copy.deepcopy(declared)
    return None


def _flow_for(db: Any, entity: Any, content_type: str, scope: Any = None) -> Optional[dict]:
    """The workflow that guards ``entity``: the platform's for its type, else, for a type the
    platform does not define, the workspace type nearest the collection it was created in, found
    through ``scope`` (a :class:`Scope`; the store ``db``'s when None)."""
    from mantle.services import type_offers as T
    flow = workflow_of(content_type)
    scope = scope if scope is not None else (StoreScope(db) if db is not None else None)
    if flow is not None or scope is None:
        return flow
    named = _named_workflow(scope, entity)
    if named is not None:
        return named
    ct = T._normalize(content_type)
    with T._lock:
        if not ct or ct in T._definitions:
            return None
    home = scope.home(entity)
    return _workspace_workflow(scope, home, ct) if home else None


#: The context field an artifact names its workflow artifact in, and the field of that artifact's
#: context that holds the block.
NAMED_FIELD = "workflow"


def _named_workflow(scope: "Scope", entity: Any) -> Optional[dict]:
    """The block of the workflow artifact ``entity`` names in its ``workflow`` field, for a type the
    platform gives no workflow: a team writes its own process as an artifact, and the type stays
    as it is. The stored version's name wins over the write's, so a write cannot drop or swap the
    workflow that guards it; a create names its own. A name that reads no well-formed block guards
    nothing."""
    name = (scope.stored_context(entity) or {}).get(NAMED_FIELD) or _ctx(entity)[0].get(NAMED_FIELD)
    if not isinstance(name, str) or not name:
        return None
    flow = (scope.context_of(name) or {}).get(NAMED_FIELD)
    return copy.deepcopy(flow) if flow is not None and not validate_workflow(flow) else None


#: How many collections up from an artifact's home a workspace type is looked for.
_SCOPE_DEPTH = 32


class Scope:
    """Where workspace types are found: the collection an artifact was created in, the context of
    each type artifact created in a collection (first by id first), and the collection a
    collection was created in."""

    def home(self, entity: Any) -> Optional[str]:
        raise NotImplementedError

    def types_in(self, collection_id: str) -> Iterable[Dict[str, Any]]:
        raise NotImplementedError

    def parent(self, collection_id: str) -> Optional[str]:
        raise NotImplementedError

    def context_of(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        """The context of artifact ``artifact_id``, or None when it cannot be read."""
        return None

    def stored_context(self, entity: Any) -> Optional[Dict[str, Any]]:
        """The context of ``entity`` as stored before this write; None on create. The write's own
        read of it (`on_create.reading_prior`) is reused, so a guarded write reads it once."""
        from mantle.services.on_create import _prior
        aid = _root(entity)
        memo = _prior.get()
        if memo is not None and aid in memo:
            exists, opened = memo[aid]
            ctx = opened.get("context") if isinstance(opened, dict) else None
            return _doc_ctx({"context": ctx})[0] if exists and ctx is not None else None
        return self.context_of(aid) if aid else None


class StoreScope(Scope):
    """Workspace types in the artifact store ``db``."""

    def __init__(self, db: Any) -> None:
        self.db = db

    def home(self, entity: Any) -> Optional[str]:
        """The collection ``entity`` was created in: its own, else its stored version's."""
        home = getattr(entity, "collection_id", None)
        if home:
            return str(home)
        aid = getattr(entity, "root_id", None) or getattr(entity, "id", None)
        stored = self.db.artifacts.get_artifact(aid) if aid else None
        return str((stored or {}).get("collection_id") or "") or None

    def types_in(self, collection_id: str) -> Iterable[Dict[str, Any]]:
        from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE
        for doc in self.db.artifacts.list_artifacts(content_type=TYPE_DEFINITION_CONTENT_TYPE,
                                                    collection_id=collection_id):
            yield _doc_ctx(doc)[0]

    def parent(self, collection_id: str) -> Optional[str]:
        from mantle.db import lattice_api
        found = lattice_api.get_origin_parent(self.db, collection_id)
        return found[0] if found else None

    def context_of(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        doc = self.db.artifacts.get_artifact(artifact_id)
        return _doc_ctx(doc)[0] if doc else None


def _workspace_workflow(scope: Scope, home: str, ct: str) -> Optional[dict]:
    """The workflow of the workspace type for ``ct`` nearest ``home``: in ``home``, else in the
    collections it was created under, nearest first. Within one collection the first by id wins."""
    from mantle.services import type_offers as T
    current, seen = home, set()
    while current and current not in seen and len(seen) < _SCOPE_DEPTH:
        seen.add(current)
        for ctx in scope.types_in(current):
            definition = ctx.get("definition")
            if T._normalize(ctx.get("target_content_type")) != ct or not isinstance(definition, dict):
                continue
            flow = definition.get("workflow")
            if flow is not None and not validate_workflow(flow):
                return copy.deepcopy(flow)
        current = scope.parent(current)
    return None


def _home(db: Any, entity: Any) -> Optional[str]:
    """The collection ``entity`` was created in, in the store ``db``."""
    return StoreScope(db).home(entity)


def check_type_definition(db: Any, entity: Any) -> None:
    """A type artifact written in a workspace is that workspace's type: it is written only by a
    person who holds admin there, its workflow is well formed (422 naming each problem), and its
    content type is not one the platform defines (409). A type the platform publishes, written
    outside any collection, is not checked here."""
    from mantle.services import type_offers as T
    from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE
    ctx, _ = _ctx(entity)
    if T._normalize(_type(entity, ctx)) != TYPE_DEFINITION_CONTENT_TYPE:
        return
    home = getattr(entity, "collection_id", None)
    if not home:
        return
    _require_admin(db, entity, str(home))
    target = T._normalize(ctx.get("target_content_type"))
    definition = ctx.get("definition")
    if not target or not isinstance(definition, dict):
        raise CreateRefused(422, "a workspace type names target_content_type and a definition")
    with T._lock:
        if target in T._definitions:
            raise TransitionRefused(f"{target} is defined by the platform; a workspace type "
                                    "cannot redefine it")
    flow = definition.get("workflow")
    if flow is not None:
        problems = validate_workflow(flow)
        if problems:
            raise CreateRefused(422, "the workflow is not well formed: " + "; ".join(problems))


def _require_admin(db: Any, entity: Any, home: str) -> None:
    from mantle.services import grant_service
    from mantle.services.acting_principal import current_acting_principal
    acting = current_acting_principal()
    who = acting.principal_id if acting is not None else getattr(entity, "created_by", None)
    if not who or not grant_service.user_has_any_action(db, str(who), home, "admin"):
        raise CreateRefused(403, "a workspace type is written by a person who holds admin on "
                                 "the workspace")


# -- the queue -------------------------------------------------------------------------------------
#
# A type whose workflow declares a ``queue`` is queued by its own state field: an artifact in
# ``open`` is pending, in ``held`` is claimed, in ``done`` is done, and in any other state is not
# on the queue. The store derives the item's task row from that field (`db.vertex`), and every
# queue move (claim, release, settle, lapse) writes that field and never a ``status`` of its own,
# so the artifact carries one state. The field is kept unsealed (`db.doc_boundary`): the store
# reads it on every write.

#: The task statuses the queue's states stand for.
_STATUS_OF = {"open": "pending", "held": "claimed", "done": "done"}


def queue_of(content_type: Any) -> Optional[Dict[str, Any]]:
    """The workflow's ``queue`` with its state ``field`` beside it (``{"field", "open", "held"[,
    "done"]}`` and any of `QUEUE_OPTIONS`) for a type whose workflow declares a queue; None for any
    other type."""
    flow = workflow_of(content_type)
    if not flow or not isinstance(flow.get("queue"), dict):
        return None
    return {**flow["queue"], "field": flow["field"]}


def per_holder(content_type: Any) -> Optional[int]:
    """The most items of ``content_type`` one holder holds at once in a collection, as its
    workflow's queue sets it; None when it sets none."""
    return (queue_of(content_type) or {}).get("per_holder")


def lease_of(content_type: Any) -> Optional[float]:
    """How many seconds a claim on an item of ``content_type`` lasts from its last renewal, as its
    workflow's queue sets it (``lease_s``); None when it sets none, and the server's lease holds."""
    return (queue_of(content_type) or {}).get("lease_s")


def open_fields(content_type: Any) -> set:
    """The context fields of ``content_type`` the store reads and so keeps unsealed: its queue's
    state field, ``order`` field and ``filter`` fields; none for a type its workflow does not queue."""
    queue = queue_of(content_type) or {}
    order = queue.get("order") or {}
    return {f for f in (queue.get("field"), order.get("field"), *(queue.get("filter") or ())) if f}


def queue_rank(doc: Optional[Dict[str, Any]]) -> Optional[int]:
    """Where a doc stands on a queue whose type names an ``order``: the count of the order's values
    from the doc's own value to the last, so the first value ranks highest, and 0 for a value the
    order does not list. None for a doc whose type's queue names no order."""
    order = (queue_of(_type_of_doc(doc)) or {}).get("order") if doc else None
    if not order:
        return None
    values, value = order["values"], _doc_ctx(doc)[0].get(order["field"])
    return len(values) - values.index(value) if value in values else 0


def _doc_ctx(doc: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    raw = doc.get("context")
    if isinstance(raw, dict):
        return raw, False
    if isinstance(raw, str) and raw:
        try:
            got = json.loads(raw)
        except ValueError:
            return {}, True
        return (got if isinstance(got, dict) else {}), True
    return {}, False


def _type_of_doc(doc: Dict[str, Any]) -> str:
    return str(doc.get("content_type") or _doc_ctx(doc)[0].get("content_type") or "")


def queue_status(doc: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
    """``(True, status)`` for a doc of a type queued by its workflow: the task status its state
    field stands for (``pending``, ``claimed`` or ``done``), None when its state is none of the
    queue's. ``(False, None)`` for any other doc, whose ``status`` field is its task status."""
    if not doc:
        return False, None
    queue = queue_of(_type_of_doc(doc))
    if queue is None:
        return False, None
    state = _doc_ctx(doc)[0].get(queue["field"])
    for key, status in _STATUS_OF.items():
        if key in queue and state == queue[key]:
            return True, status
    return True, None


def queue_patch(doc: Dict[str, Any], fields: Dict[str, Any]) -> Dict[str, Any]:
    """``fields`` of a queue move, as written on ``doc``: for a type queued by its workflow, the
    move's ``status`` becomes the state field in its context (pending to open, claimed to held,
    done to done). Any other doc takes ``fields`` as they are. ValueError for a status the type's
    queue has no state for (``done`` with no ``done`` declared)."""
    if "status" not in fields:
        return fields
    queue = queue_of(_type_of_doc(doc))
    if queue is None:
        return fields
    status = fields["status"]
    key = next((k for k, s in _STATUS_OF.items() if s == status), None)
    if key is None or key not in queue:
        raise ValueError(f"the workflow's queue has no state for {status!r}")
    out = {k: v for k, v in fields.items() if k != "status"}
    ctx, as_string = _doc_ctx(doc)
    ctx = dict(ctx)
    ctx[queue["field"]] = queue[key]
    out["context"] = json.dumps(ctx) if as_string else ctx
    return out


# -- the checks ------------------------------------------------------------------------------------

def _ctx(entity: Any) -> Tuple[Dict[str, Any], bool]:
    from mantle.services.on_create import _ctx_of
    return _ctx_of(getattr(entity, "context", None))


def _type(entity: Any, ctx: Dict[str, Any]) -> str:
    return str(getattr(entity, "content_type", None) or ctx.get("content_type") or "")


def _blank(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _root(entity: Any) -> str:
    """The id a rule's edges point at: an entity's or a stored doc's root, else its id."""
    if isinstance(entity, dict):
        return str(entity.get("root_id") or entity.get("id") or "")
    return str(getattr(entity, "root_id", None) or getattr(entity, "id", None) or "")


def check_create(entity: Any, db: Any = None, scope: Optional[Scope] = None) -> Optional[dict]:
    """A create of a workflow type starts in ``initial``: filled in when left out, refused otherwise.
    A type artifact written in a workspace is checked as that workspace's type. Answers the
    workflow, for :func:`after_create`; None for a type with none."""
    from mantle.services.on_create import _put_ctx
    if db is not None:
        check_type_definition(db, entity)
    ctx, as_string = _ctx(entity)
    flow = _flow_for(db, entity, _type(entity, ctx), scope)
    if not flow:
        return None
    field = flow["field"]
    change = _entered(flow, flow["initial"])
    if _blank(ctx.get(field)):
        change[field] = flow["initial"]
    elif ctx[field] != flow["initial"]:
        raise TransitionRefused(f"a new {_type(entity, ctx)} starts in {flow['initial']!r}, "
                                f"not {ctx[field]!r}")
    if change:
        ctx.update(change)
        _put_ctx(entity, ctx, as_string)
    guard = (flow.get("create") or {}).get("guard")
    if guard:
        failed = _guard_fails(db, entity, ctx, guard, by_rule=_by_rule.get(), flow=flow)
        if failed:
            raise TransitionRefused(f"a new {_type(entity, ctx)} is refused: {failed}")
    return flow


def check_write(db: Any, entity: Any, scope: Optional[Scope] = None
                ) -> Tuple[Optional[dict], Optional[Tuple[dict, str, str]]]:
    """:func:`check_update`, answering also the workflow that guards the write (None for a type
    with none), for :func:`after_write`."""
    seen: Dict[str, Any] = {}
    move = _check_update(db, entity, seen, scope)
    return seen.get("flow"), move


def check_update(db: Any, entity: Any, scope: Optional[Scope] = None) -> Optional[Tuple[dict, str, str]]:
    """Refuse a change of the state field that is not a declared transition whose guard holds.
    Answers ``(workflow, from, to)`` for a move, None for a write that keeps the state."""
    return _check_update(db, entity, None, scope)


def _check_update(db: Any, entity: Any,
                  seen: Optional[Dict[str, Any]], scope: Optional[Scope] = None) -> Optional[Tuple[dict, str, str]]:
    from mantle.services.on_create import _put_ctx, _stored_context
    check_type_definition(db, entity)
    ctx, as_string = _ctx(entity)
    flow = _flow_for(db, entity, _type(entity, ctx), scope)
    if not flow:
        return None
    if seen is not None:
        seen["flow"] = flow
    field = flow["field"]
    exists, stored = _stored_context(db, getattr(entity, "id", None))
    if not exists:
        return None
    if stored is None:
        if not _blank(ctx.get(field)):
            raise TransitionRefused(f"the stored {field} cannot be read here, so it cannot be changed")
        return None
    before, after = stored.get(field), ctx.get(field)
    if _blank(after):
        if not _blank(before):
            ctx[field] = before
            _put_ctx(entity, ctx, as_string)
        return None
    if after == before:
        return None
    moves = [t for t in flow["transitions"] if before in _names(t.get("from")) and t.get("to") == after]
    if not moves:
        raise TransitionRefused(f"{field} does not move from {before!r} to {after!r}: "
                                "no transition of the workflow allows it")
    why = []
    for t in moves:
        failed = _guard_fails(db, entity, ctx, t.get("guard") or {}, by_rule=_by_rule.get(), stored=stored,
                              flow=flow)
        if not failed:
            entered = _entered(flow, after)
            if entered:
                ctx.update(entered)
                _put_ctx(entity, ctx, as_string)
            return flow, before, after
        why.append(failed)
    raise TransitionRefused(f"{field} {before!r} to {after!r} is refused: {'; '.join(why)}")


def ask_move(db: Any, entity: Any, to: str) -> Dict[str, Any]:
    """Whether writing ``entity`` with its state field set to ``to`` would move it: the verdict
    `check_update` gives that write, with nothing written and no event. ``entity`` is the artifact
    as the write would send it (its context and content); it is changed here, so pass a copy.

    Answers ``{allowed, field, current, to, reason, status}``: ``reason`` and ``status`` are the
    refusal the write would answer, None when it is allowed. A type with no workflow has no state
    field, so nothing guards the write: allowed, with ``field`` None."""
    from mantle.services.on_create import _put_ctx, _stored_context
    ctx, as_string = _ctx(entity)
    flow = _flow_for(db, entity, _type(entity, ctx))
    out: Dict[str, Any] = {"allowed": True, "field": None, "current": None, "to": to,
                           "reason": None, "status": None}
    if not flow:
        return out
    field = flow["field"]
    _, stored = _stored_context(db, getattr(entity, "id", None))
    out.update(field=field, current=(stored or {}).get(field))
    ctx[field] = to
    _put_ctx(entity, ctx, as_string)
    try:
        check_update(db, entity)
    except CreateRefused as e:
        out.update(allowed=False, reason=str(e.detail), status=e.status_code)
    return out


def _guard_fails(db: Any, entity: Any, ctx: Dict[str, Any], guard: dict, *, by_rule: bool,
                 stored: Optional[Dict[str, Any]] = None, flow: Optional[dict] = None) -> str:
    """Why ``guard`` does not hold on ``ctx`` (the context as written; ``stored``, as it was before
    the write, for ``holder``); "" when it holds."""
    missing = [f for f in guard.get("required") or [] if _blank(ctx.get(f))]
    if missing:
        return f"it needs {', '.join(missing)}"
    for field, pattern in (guard.get("matches") or {}).items():
        value = ctx.get(field)
        if not isinstance(value, str) or not re.search(pattern, value):
            return f"{field} must match {pattern}"
    role = guard.get("grant")
    if role and not by_rule and not _holds_role(db, entity, role):
        return f"it takes the {role} role on the artifact"
    field = guard.get("holder")
    if field and not by_rule and not _is_holder((stored if stored is not None else ctx).get(field)):
        return f"only the holder named in {field} makes it"
    within = guard.get("within")
    if within and not _within((stored if stored is not None else ctx).get(within["field"]),
                              within["seconds"]):
        return f"within: it is made only within {within['seconds']} seconds of {within['field']}"
    patterns = guard.get("content_lines")
    if patterns:
        text = _content_text(entity)
        if text is None:
            return "content_lines: the content is not text"
        lines = text.splitlines()
        for pattern in patterns:
            if not any(re.search(pattern, line) for line in lines):
                return f"content_lines: no line of the content matches {pattern}"
    unique = guard.get("unique")
    if unique:
        why = _duplicate(db, entity, ctx, unique, flow or {})
        if why:
            return why
    linked = guard.get("none_linked")
    if linked:
        return _linked_live(db, entity, linked["edge"], set(linked["states"]))
    return ""


def _key(value: Any) -> str:
    return value.strip().casefold() if isinstance(value, str) else json.dumps(value, sort_keys=True)


def _duplicate(db: Any, entity: Any, ctx: Dict[str, Any], field: str, flow: dict) -> str:
    """Why a ``unique`` guard fails: a live item of the same type, created in the same collection and
    not done, holds the same value of ``field``; "" when none does or the value is blank."""
    if _blank(ctx.get(field)) or db is None:
        return ""
    home = _home(db, entity)
    if not home:
        return ""
    from mantle.services.on_create import _stored_context
    ct = _type(entity, ctx)
    state_field = flow.get("field")
    done = ({(flow.get("queue") or {}).get("done")} if flow.get("queue")
            else {s for s, v in (flow.get("states") or {}).items() if (v or {}).get("closes")})
    want, me, seen = _key(ctx.get(field)), _root(entity), set()
    rows = list(db.artifacts.list_artifacts(content_type=ct, collection_id=home, limit=LINKED_LIMIT + 1))
    if len(rows) > LINKED_LIMIT:
        return f"unique: more than {LINKED_LIMIT} {ct} items here, too many to check {field}"
    for doc in rows:
        root = str(doc.get("root_id") or doc.get("id") or "")
        if not root or root == me or root in seen:
            continue
        seen.add(root)
        _, other = _stored_context(db, doc.get("id"))
        if other is None:
            return f"unique: {root} cannot be read here, so {field} cannot be checked"
        if state_field and other.get(state_field) in done:
            continue
        if not _blank(other.get(field)) and _key(other.get(field)) == want:
            return f"unique: {root} is live with the same {field} {other.get(field)!r}"
    return ""


def _epoch(value: Any) -> Optional[float]:
    """``value``, an ISO time (UTC when it names no zone), in epoch seconds; None for a missing or
    unparsable one."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        at = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return at.timestamp()


def _within(value: Any, seconds: float) -> bool:
    """Whether now (`_now`) is at most ``seconds`` after ``value``, an ISO time (UTC when it names no
    zone); False for a missing or unparsable one."""
    at = _epoch(value)
    return at is not None and _now() - at <= seconds


def _content_text(entity: Any) -> Optional[str]:
    """The artifact's content as text, as the write leaves it; None when it is not text (bytes
    that are not UTF-8, or content still sealed here)."""
    if getattr(entity, "content_encrypted", False):
        return None
    content = getattr(entity, "content", None)
    if isinstance(content, bytes):
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return None
    return content if isinstance(content, str) else None


def _linked_live(db: Any, entity: Any, edge: str, states: set) -> str:
    """Why a ``none_linked`` guard fails: one artifact ``entity`` links to by ``edge`` whose own
    workflow field is in ``states``, or more links than `LINKED_LIMIT`; "" when none is."""
    from mantle.db import lattice_api
    from mantle.db.edge import EdgesTruncated
    root = _root(entity)
    targets: List[str] = []
    for label in dict.fromkeys((lattice_api._stored_label(edge), edge)):
        try:
            rows = db.graph.edges_of(root, label=label, direction="out", limit=LINKED_LIMIT) or []
        except EdgesTruncated:
            return f"it links to more than {LINKED_LIMIT} artifacts by {edge}, too many to check"
        targets += [e["dst"] for e in rows if e.get("dst") and e["dst"] not in targets]
    if len(targets) > LINKED_LIMIT:
        return f"it links to more than {LINKED_LIMIT} artifacts by {edge}, too many to check"
    from types import SimpleNamespace

    from mantle.services.on_create import _stored_context
    # One read for every target. A target's state is read from its context as stored, where a
    # queued type keeps its state field in the clear (`doc_boundary.sealable_keys`); only a target
    # whose state field is sealed is opened. Each (type, collection) has its workflow resolved
    # once, however many targets share it.
    docs = db.artifacts.get_many(targets)
    flows: Dict[Tuple[str, str], Optional[dict]] = {}
    for target in targets:
        doc = docs.get(target)
        if not doc:
            continue
        ct = _type_of_doc(doc)
        key = (ct, str(doc.get("collection_id") or ""))
        if key not in flows:
            other = SimpleNamespace(**{k: doc.get(k) for k in ("id", "root_id", "collection_id")},
                                    content_type=ct)
            flows[key] = _flow_for(db, other, ct)
        flow = flows[key]
        if not flow:
            continue
        clear = _doc_ctx(doc)[0]
        if flow["field"] in clear:
            state = clear.get(flow["field"])
        else:
            _, ctx = _stored_context(db, target)
            if ctx is None:
                return f"none_linked: {target} is linked by {edge} and its state cannot be read here"
            state = ctx.get(flow["field"])
        if state in states:
            return f"none_linked: {target} is linked by {edge} and still {state}"
    return ""


def _is_holder(value: Any) -> bool:
    """Whether the acting principal's id is ``value``, the field a ``holder`` guard names."""
    from mantle.services.acting_principal import current_acting_principal
    acting = current_acting_principal()
    return acting is not None and not _blank(value) and str(value) == str(acting.principal_id)


def _holds_role(db: Any, entity: Any, role: str) -> bool:
    """Whether the acting principal holds every permission ``role`` carries, on the artifact or on
    a collection it is in."""
    from mantle.services import grant_service, role_presets
    from mantle.services.acting_principal import current_acting_principal
    acting = current_acting_principal()
    if acting is None:
        return False
    wanted = [k for k, v in role_presets.permissions_for_role(db, role).items() if v]
    if not wanted:
        return False
    root = _root(entity)
    held = dict(grant_service.effective_flags(db, acting.principal_id, root))
    for e in db.graph.edges_of(root, direction="in") or []:
        if e.get("src"):
            for flag, on in grant_service.effective_flags(db, acting.principal_id, e["src"]).items():
                held[flag] = held.get(flag, False) or on
    return all(held.get(flag) for flag in wanted)


# -- the rules -------------------------------------------------------------------------------------

def _entered(flow: dict, state: str) -> Dict[str, Any]:
    """The fields the ``enters`` rules of ``state`` write, their ``{"of": ...}`` values resolved
    now: the acting principal's id (None when no one acts) and the time."""
    out: Dict[str, Any] = {}
    for rule in flow.get("rules") or []:
        if rule.get("on") != "enters" or rule.get("state") != state:
            continue
        for k, v in (rule.get("set") or {}).items():
            out[k] = _resolved(v)
    return out


def _resolved(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    if value["of"] == "now":
        return datetime.fromtimestamp(_now(), timezone.utc).isoformat(timespec="seconds").replace(
            "+00:00", "Z")
    from mantle.services.acting_principal import current_acting_principal
    acting = current_acting_principal()
    return str(acting.principal_id) if acting is not None else None


#: Set while a rule writes: its write is held to the transitions and not to a ``grant`` or ``holder``
#: guard.
_by_rule: contextvars.ContextVar[bool] = contextvars.ContextVar("workflow_by_rule", default=False)


@contextmanager
def by_rule() -> Iterator[None]:
    token = _by_rule.set(True)
    try:
        yield
    finally:
        _by_rule.reset(token)


def after_create(db: Any, entity: Any, flow: Optional[dict], *, rows: Any = None) -> None:
    """In the create's transaction: arm the ``stays`` rules of the state it starts in, and its
    ``due`` rules at the times its fields hold. ``rows`` is as for :func:`arm`."""
    if flow and _stays_of(flow):
        arm(db, _root(entity), flow, flow["initial"], rows=rows)
    if flow and _dues_of(flow):
        arm_due(db, _root(entity), flow, _ctx(entity)[0], rows=rows)


def after_write(db: Any, entity: Any, flow: Optional[dict],
                move: Optional[Tuple[dict, str, str]], *, rows: Any = None) -> None:
    """In an update's transaction: :func:`after_move`; for a write that keeps the state, the
    ``stays`` rules of its state armed again from now (a rule's own write excepted), so a stay is
    counted from the last change; and the ``due`` rules armed again at the times the written
    fields hold. ``rows`` is as for :func:`arm`."""
    after_move(db, entity, move, rows=rows)
    if flow and not move and not _by_rule.get() and _stays_of(flow):
        arm(db, _root(entity), flow, _ctx(entity)[0].get(flow["field"]), rows=rows)
    if flow and _dues_of(flow):
        arm_due(db, _root(entity), flow, _ctx(entity)[0], rows=rows)


def queue_move(doc: Optional[Dict[str, Any]]) -> Optional[Tuple[dict, Optional[str], str]]:
    """``(workflow, None, to)`` for a stored doc a queue move wrote (a claim, release or settle
    writes the state field and nothing else moves it), for ``after_move``; None for a doc of a type
    its workflow does not queue."""
    if not doc:
        return None
    flow = workflow_of(_type_of_doc(doc))
    if not flow or not isinstance(flow.get("queue"), dict):
        return None
    to = _doc_ctx(doc)[0].get(flow["field"])
    return (flow, None, to) if isinstance(to, str) else None


def after_move(db: Any, entity: Any, move: Optional[Tuple[dict, Optional[str], str]], *,
               rows: Any = None) -> None:
    """In the write's transaction: arm the ``stays`` rules of the state it moves into, dropping
    those of the state it left. Once the write commits: run the rules of a move into a state that
    closes. ``entity`` is the artifact moved, or its stored doc. Every move reaches it: a PATCH
    (``check_update``) and each queue move (``queue_move``). With no ``db`` (the core, which
    passes its ``rows``), only the ``stays`` rules are armed: the core runs :func:`after_closes`
    itself once its write commits."""
    if not move:
        return
    flow, _, to = move
    arm(db, _root(entity), flow, to, rows=rows)
    if db is not None and (_closes_rules(move) or _notify_rules(move)):
        db.conn.after_commit(lambda: after_committed(entity, move, Items(db)))


def after_committed(entity: Any, move: Optional[Tuple[dict, Optional[str], str]],
                    items: "Items") -> None:
    """Once a move has committed: its ``closes`` rules, then its ``notify`` rules. A rule that
    cannot run is logged; the move stays written."""
    for run in (after_closes, after_notify):
        try:
            run(entity, move, items)
        except Exception:
            logger.warning("workflow: the %s rules after %s did not run", run.__name__,
                           _root(entity), exc_info=True)


def _notify_rules(move: Optional[Tuple[dict, Optional[str], str]]) -> List[dict]:
    """The ``enters`` rules with ``notify`` that a move into their state runs."""
    if not move:
        return []
    flow, _, to = move
    return [r for r in flow.get("rules") or []
            if r.get("on") == "enters" and r.get("state") == to and isinstance(r.get("notify"), dict)]


def after_notify(entity: Any, move: Optional[Tuple[dict, Optional[str], str]],
                 items: "Items") -> int:
    """Once a move has committed: one notice for each principal a ``notify`` rule of the state it
    entered names, put through ``items`` in their Inbox when they read the artifact. Answers how
    many were put."""
    rules = _notify_rules(move)
    if not rules:
        return 0
    ctx = _ctx(entity)[0]
    title = str(ctx.get("title") or "").strip()[:200]
    sent = 0
    for rule in rules:
        who = ctx.get(rule["notify"]["of"])
        if isinstance(who, str) and who and items.notify(who, _root(entity), title, move[2]):
            sent += 1
    return sent


def _closes_rules(move: Optional[Tuple[dict, Optional[str], str]]) -> List[dict]:
    """The ``closes`` rules a move runs: its workflow's, when it moves into a state that closes."""
    if not move:
        return []
    flow, _, to = move
    if not (flow["states"].get(to) or {}).get("closes"):
        return []
    return [r for r in flow.get("rules") or [] if r.get("on") == "closes"]


def after_closes(entity: Any, move: Optional[Tuple[dict, Optional[str], str]],
                 items: "Items") -> int:
    """Once a move into a state that closes has committed: wake what waits on ``entity`` by its
    workflow's ``closes`` rules, read and written through ``items``. Answers how many moved."""
    rules = _closes_rules(move)
    if not rules:
        return 0
    flow = move[0]
    queue = {"field": flow["field"], **flow["queue"]} if isinstance(flow.get("queue"), dict) else None
    return wake(None, _root(entity), rules, queue, items=items)


def _woken(ctx: Dict[str, Any], wake_: dict, queue: Optional[Dict[str, str]]) -> Dict[str, Any]:
    """The fields a rule writes on one waiter: ``set``, with each ``restore`` field taken from the
    field it was kept in and that field cleared; the queue's open state alone when a kept field
    is empty."""
    restore = wake_.get("restore") or {}
    if not restore:
        return dict(wake_["set"])
    if any(_blank(ctx.get(kept)) for kept in restore.values()):
        return {queue["field"]: queue["open"]} if queue else {}
    change = dict(wake_["set"])
    for field, kept in restore.items():
        change[field] = ctx.get(kept)
        change[kept] = None
    return change


def wake(db: Any, closed_id: str, rules: List[dict],
         queue: Optional[Dict[str, str]] = None, *, items: Optional["Items"] = None) -> int:
    """Apply each rule's ``set`` (and ``restore``) to the artifacts whose ``edge`` points to
    ``closed_id``, read and written through ``items`` as it acts (the platform, on the store
    path); ``queue`` (the workflow's, with its field) is where a waiter with nothing kept goes. A
    waiter the workflow will not move is logged and left. Answers how many moved."""
    items = Items(db) if items is None else items
    moved = 0
    with items.acting():
        for rule in rules:
            for waiter in items.waiters(closed_id, rule["wake"]["edge"]):
                entity = items.get(waiter)[0]
                if entity is None:
                    continue
                ctx, as_string = _ctx(entity)
                change = _woken(ctx, rule["wake"], queue)
                if all(ctx.get(k) == v for k, v in change.items()):
                    continue
                ctx.update(change)
                entity.context = json.dumps(ctx) if as_string else ctx
                try:
                    with by_rule():
                        items.put(entity)
                    moved += 1
                except TransitionRefused as e:
                    logger.warning("workflow rule: %s waits on %s, which closed, and was not moved: %s",
                                   waiter, closed_id, e.reason)
    return moved


# -- stays rules ---------------------------------------------------------------------------------

def _stays_of(flow: dict, state: Any = None) -> List[dict]:
    """The ``stays`` bodies of ``flow``'s rules; with ``state``, those on that state only."""
    return [r["stays"] for r in flow.get("rules") or []
            if isinstance(r, dict) and r.get("on") == "stays" and isinstance(r.get("stays"), dict)
            and (state is None or r["stays"].get("state") == state)]


def _rule_key(stays: dict) -> str:
    """One ``stays`` rule's name in ``workflow_stay``: the rule itself, so a changed rule is a new one."""
    return json.dumps(stays, sort_keys=True)


def _stay_store(db: Any) -> Any:
    """The SQLite store ``workflow_stay`` lives in, or None where there is none (a test double)."""
    store = getattr(getattr(db, "artifacts", None), "db", None)
    return store if hasattr(store, "write") and hasattr(store, "read") else None


class Items:
    """Where a rule sweep reads and writes one artifact, and as whom. This is the store path's:
    `lattice_api`, as the platform. The core passes its own (`mantle.core.service.Core`)."""

    def __init__(self, db: Any) -> None:
        self.db = db

    def get(self, root: str) -> Tuple[Any, Optional[dict]]:
        """The artifact and its workflow, or ``(None, None)`` when it is gone."""
        from mantle.db import lattice_api
        entity = lattice_api.get_artifact(self.db, root, strict=False)
        if entity is None:
            return None, None
        return entity, _flow_for(self.db, entity, _type(entity, _ctx(entity)[0]))

    def put(self, entity: Any) -> None:
        from mantle.db import lattice_api
        lattice_api.update_artifact(self.db, entity)

    def waiters(self, target: str, edge: str) -> List[str]:
        """The artifacts that point to ``target`` by ``edge``, each once."""
        from mantle.db import lattice_api
        found: List[str] = []
        for label in dict.fromkeys((lattice_api._stored_label(edge), edge)):
            for e in self.db.graph.edges_of(target, label=label, direction="in") or []:
                if e.get("src") and e["src"] not in found:
                    found.append(e["src"])
        return found

    def acting(self) -> Any:
        from mantle.services.system_identity import system_acting_context
        return system_acting_context(scope="workflow.rule")

    def notify(self, principal: str, about: str, title: str, state: str) -> bool:
        """A notice for ``principal`` in their Inbox that ``about`` entered ``state``, when they read
        it and have an Inbox. Whether it was put."""
        import uuid
        from mantle.db import access, lattice_api as store
        from mantle.services.seed_provisioning.user_provisioning import inbox_of
        if not access.may(self.db, about, principal, "read"):
            return False
        inbox = inbox_of(self.db, principal)
        if not inbox:
            return False
        notice = {"id": str(uuid.uuid4()), "content_type": NOTICE_CT, "collection_id": inbox,
                  "state": "live", "created_by": principal,
                  "context": json.dumps({"content_type": NOTICE_CT, "title": title or "Untitled",
                                         "about": about, "state": state})}
        self.db.artifacts.put_artifact(notice)
        store.add_artifact_to_collection(self.db, inbox, notice["id"], origin=True)
        from mantle.db import doc_boundary
        doc_boundary.emit_artifact_change(notice, doc_boundary.CREATED)
        from mantle.services import webpush
        webpush.tell(store.list_collection_artifacts(self.db, inbox), title, about)
        return True


def arm(db: Any, root: str, flow: dict, state: Any, *, rows: Any = None) -> None:
    """``root`` is now in ``state``, or was written there: drop its rows and arm each ``stays``
    rule on ``state`` to fall due its ``seconds`` from now. ``rows`` is the store the rows live in,
    the store under ``db`` when None."""
    store = _stay_store(db) if rows is None else rows
    if store is None or not root:
        return
    import sqlite3
    try:
        with store.write() as cur:
            cur.execute("DELETE FROM workflow_stay WHERE root_id = ?", (root,))
            for stays in _stays_of(flow, state):
                cur.execute("INSERT OR IGNORE INTO workflow_stay(root_id, rule, due_at, fired) "
                            "VALUES(?, ?, ?, 0)", (root, _rule_key(stays),
                                                   _now() + float(stays["seconds"])))
    except sqlite3.OperationalError:
        logger.warning("workflow: the stays rules of %s could not be armed", root, exc_info=True)


def arm_existing(db: Any, content_type: str) -> int:
    """Arm the ``stays`` rules of the platform's workflow for ``content_type`` on each live artifact
    of the type already in a rule's state, due from now, and its ``due`` rules at the times the
    artifacts' fields hold, when those rules differ from the ones last armed for the type. A row
    already armed is kept. Answers how many were armed."""
    flow = workflow_of(content_type)
    store = _stay_store(db)
    if store is None or not flow:
        return 0
    dues = _dues_of(flow)
    mark_key = "workflow.stays.armed.%s" % content_type
    mark = json.dumps(sorted([_rule_key(s) for s in _stays_of(flow)] +
                             ["due:" + _rule_key(d) for d in dues]))
    try:
        row = store.read().execute("SELECT v FROM meta WHERE k = ?", (mark_key,)).fetchone()
    except Exception:  # noqa: BLE001 — no meta table: nothing to compare with
        row = None
    if (row[0] if row else json.dumps([])) == mark:
        return 0
    armed, at = 0, _now()
    with store.write() as cur:
        for doc in db.artifacts.list_artifacts(content_type=content_type):
            root = str(doc.get("root_id") or doc.get("id") or "")
            ctx = _doc_ctx(doc)[0]
            for stays in _stays_of(flow, ctx.get(flow["field"])):
                cur.execute("INSERT OR IGNORE INTO workflow_stay(root_id, rule, due_at, fired) "
                            "VALUES(?, ?, ?, 0)", (root, _rule_key(stays), at + float(stays["seconds"])))
                armed += cur.rowcount or 0
            for due in dues:
                when = _epoch(ctx.get(due["field"]))
                if when is not None:
                    cur.execute("INSERT OR IGNORE INTO workflow_due(root_id, rule, due_at) "
                                "VALUES(?, ?, ?)", (root, _rule_key(due), when))
                    armed += cur.rowcount or 0
        cur.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (mark_key, mark))
    return armed


def sweep_stays(db: Any, *, limit: int = STAYS_LIMIT, rows: Any = None,
                items: Optional[Items] = None) -> int:
    """Write ``set`` on each artifact whose ``stays`` rule has fallen due, through the workflow's
    check, as ``items`` acts (the platform, on the store path), and mark the rule fired for this
    stay. A rule the artifact's workflow no longer has, or an artifact gone or no longer in the
    state, drops its row. A write the workflow refuses is logged and not tried again. Answers how
    many were written."""
    import sqlite3
    store = _stay_store(db) if rows is None else rows
    if store is None:
        return 0
    try:
        due = store.read().execute(
            "SELECT root_id, rule FROM workflow_stay WHERE fired = 0 AND due_at <= ? "
            "ORDER BY due_at LIMIT ?", (_now(), int(limit))).fetchall()
    except sqlite3.OperationalError:
        return 0
    items = items or Items(db)
    written = 0
    with items.acting():
        for root, key in due:
            written += _stay_fires(items, store, str(root), str(key))
    return written


def _stay_fires(items: Items, store: Any, root: str, key: str) -> int:
    entity, flow = items.get(root)
    ctx, as_string = _ctx(entity) if entity is not None else ({}, False)
    stays = next((s for s in _stays_of(flow, ctx.get(flow["field"])) if _rule_key(s) == key),
                 None) if flow else None
    with store.write() as cur:
        if stays is None:
            cur.execute("DELETE FROM workflow_stay WHERE root_id = ? AND rule = ?", (root, key))
            return 0
        cur.execute("UPDATE workflow_stay SET fired = 1 WHERE root_id = ? AND rule = ?", (root, key))
    if all(ctx.get(k) == v for k, v in stays["set"].items()):
        return 0
    ctx.update(stays["set"])
    entity.context = json.dumps(ctx) if as_string else ctx
    try:
        with by_rule():
            items.put(entity)
    except TransitionRefused as e:
        logger.warning("workflow rule: %s stayed in %s and was not written: %s",
                       root, stays["state"], e.reason)
        return 0
    return 1


# -- due rules -----------------------------------------------------------------------------------

def _dues_of(flow: dict) -> List[dict]:
    """The ``due`` bodies of ``flow``'s rules."""
    return [r["due"] for r in flow.get("rules") or []
            if isinstance(r, dict) and r.get("on") == "due" and isinstance(r.get("due"), dict)]


def arm_due(db: Any, root: str, flow: dict, ctx: Dict[str, Any], *, rows: Any = None) -> None:
    """Arm each ``due`` rule of ``flow`` on ``root`` at the time its field holds in ``ctx``, or drop
    it when the field is empty or not a time. ``rows`` is as for :func:`arm`."""
    import sqlite3
    store = _stay_store(db) if rows is None else rows
    if store is None or not root:
        return
    try:
        with store.write() as cur:
            for due in _dues_of(flow):
                at = _epoch(ctx.get(due["field"]))
                if at is None:
                    cur.execute("DELETE FROM workflow_due WHERE root_id = ? AND rule = ?",
                                (root, _rule_key(due)))
                else:
                    cur.execute("INSERT OR REPLACE INTO workflow_due(root_id, rule, due_at) "
                                "VALUES(?, ?, ?)", (root, _rule_key(due), at))
    except sqlite3.OperationalError:
        logger.warning("workflow: the due rules of %s could not be armed", root, exc_info=True)


def sweep_due(db: Any, *, limit: int = STAYS_LIMIT, rows: Any = None,
              items: Optional[Items] = None) -> int:
    """Move each artifact whose ``due`` time has passed to the rule's state and clear its field,
    through the move path, as ``items`` acts (the platform, on the store path). A rule the workflow
    no longer has, an artifact gone, or a field no longer past drops or re-arms its row; a move the
    workflow refuses is logged and its row dropped. Answers how many moved."""
    import sqlite3
    store = _stay_store(db) if rows is None else rows
    if store is None:
        return 0
    try:
        due = store.read().execute(
            "SELECT root_id, rule FROM workflow_due WHERE due_at <= ? ORDER BY due_at LIMIT ?",
            (_now(), int(limit))).fetchall()
    except sqlite3.OperationalError:
        return 0
    items = items or Items(db)
    moved = 0
    with items.acting():
        for root, key in due:
            moved += _due_fires(items, store, str(root), str(key))
    return moved


def _due_fires(items: Items, store: Any, root: str, key: str) -> int:
    def drop() -> None:
        with store.write() as cur:
            cur.execute("DELETE FROM workflow_due WHERE root_id = ? AND rule = ?", (root, key))

    entity, flow = items.get(root)
    ctx, as_string = _ctx(entity) if entity is not None else ({}, False)
    due = next((d for d in _dues_of(flow) if _rule_key(d) == key), None) if flow else None
    if due is None:
        drop()
        return 0
    at = _epoch(ctx.get(due["field"]))
    if at is None or at > _now():
        arm_due(None, root, flow, ctx, rows=store)
        return 0
    ctx[due["field"]] = None
    ctx[flow["field"]] = due["to"]
    entity.context = json.dumps(ctx) if as_string else ctx
    try:
        with by_rule():
            items.put(entity)
    except TransitionRefused as e:
        logger.warning("workflow rule: %s fell due and was not moved to %s: %s",
                       root, due["to"], e.reason)
        drop()
        return 0
    return 1


__all__ = ["Items", "TransitionRefused", "after_create", "after_move", "after_write", "arm", "arm_due",
           "arm_existing", "check_create", "check_update", "check_write", "queue_move", "queue_of", "queue_patch",
           "queue_status", "sweep_due",
           "sweep_stays", "validate_workflow", "wake", "workflow_of"]
