"""What a content type says gives its artifacts their title, description and tags.

A type's `type.json` may carry an ``offer`` block beside its ``describer``:

    "offer": {
      "title":       ["title", "context.title", "name", "lemmas.0"],
      "description": ["description", "context.description"],
      "tags":        ["lemmas"]
    }

Each entry is a list of paths into the artifact. A path's first segment is a top-level field;
``context.<key>`` reads the artifact's structured context; a number indexes a list. ``title`` and
``description`` take the first path that holds a non-empty value; ``tags`` takes every value of
every path. A type that declares a key replaces the inherited list for that key; a key it leaves
out comes from the types it ``inherits``, then its major type's wildcard (``text/*``), then
:data:`DEFAULT_OFFER`.

Crystal holds the type registry. It publishes each persona's definitions here through
``PUT /type-definitions/{server}``, and each one is stored as a system-owned
``application/vnd.agience.type+json`` artifact, so a restart reloads them from the store.

A type may also say what its artifacts hold, and every create and update is checked against it
(`context_problems`, `edge_problem`). A field in ``fields`` may carry ``type`` (one of
`FIELD_TYPES`), ``required``, ``immutable``, ``values`` (an enum's list) and ``min``/``max`` (an
int's bounds); each key comes from the nearest type in the lineage that declares it, so a child
type keeps what its parent requires. ``"closed": true`` refuses a field the lineage does not
name. ``"edges": {label: [content types]}`` names the links an artifact of the type may make and
the types each may point to (an empty list: any). A type that declares none of these is written
as it always was.

A type may say who its artifacts are for: ``"audience": "person"`` for what a person makes and
reads (a note, a chat, a collection), ``"platform"`` for what the platform keeps for itself (an
operator, a host, a key). It comes from the nearest type in the lineage that declares it
(`audience`), so ``text/*`` saying ``person`` covers every text type below it. Recall reads it to
leave platform artifacts out of a person's results, and `offers` hands it to the app, so the create
list and the Type filter read the same answer.

A type may also name the change events its artifacts send and who hears them without asking:

    "events": {
      "kinds":       ["artifact.updated"],
      "subscribers": ["context.holder", "context.watchers"]
    }

``kinds`` lists event names, each one exact or a glob (``artifact.*``). ``subscribers`` lists paths
into the artifact, read as the offer's are; each value found is a principal id. When an artifact of
the type sends a matching event, every principal those paths name has it delivered on its
``/events`` socket under the ``@default`` subscription, with no subscribe call, and only if that
principal may read the artifact (`default_subscribers`, `routers/events_router.py`). The block comes
whole from the nearest type in the lineage that declares it. Only
system-owned definitions are read: Mantle's create endpoint is label-blind, so a definition
any user wrote would otherwise decide how everyone's artifacts are indexed (the boundary
`services/issuers.py` draws for issuers).
"""
from __future__ import annotations

import contextlib
import copy
import fnmatch
import functools
import json
import logging
import re
import threading
import time
import uuid
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Tuple

from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE

logger = logging.getLogger(__name__)

OFFER_KEYS: Tuple[str, ...] = ("title", "description", "tags")

#: The offer of a type that declares none: what the indexer read before types could say.
DEFAULT_OFFER: Dict[str, Tuple[str, ...]] = {
    "title": ("title", "context.title", "name"),
    "description": ("description", "context.description"),
    "tags": (),
}

_lock = threading.Lock()
#: content type -> its published definition (the whole type.json).
_definitions: Dict[str, dict] = {}
#: Built once per definition set by `set_definitions`, so a write validates nothing and walks each
#: type's lineage once: which types' `fields` and `offer` blocks are valid, each type's lineage,
#: and the field rules resolved for a type (read through `_resolved`).
_fields_valid: Dict[str, bool] = {}
_offer_valid: Dict[str, bool] = {}
_lineages: Dict[str, List[str]] = {}
_resolved_rules: Dict[Tuple[str, str], Dict[str, dict]] = {}
#: Counts the definition sets: a rule resolved under one set is not kept once another is set.
_generation = 0
#: The store the definitions were last loaded from, and whether a type artifact has been written
#: to it since (`_changed`, run by the store's write path once such a write commits), so the next
#: reader loads them again. Writes this process does not see (another worker, a raw update) are
#: caught by the type's mark (`vertex.content_type_mark`), read at most every MARK_S seconds.
_store: Any = None
_stale = False
_mark: Any = None
_mark_read = 0.0
MARK_S = 2.0
#: Set on a thread while it reloads, so the readers the load itself calls read what is there.
_reloading = threading.local()
#: Why the last load of the definitions failed, or None while the definitions in hand are the
#: store's. While it is set no type's rules are known: a write that checks them is refused
#: (`on_create`) and `/health` reports not ready. A load that succeeds clears it.
_load_error: Optional[str] = None
#: How often a failed load is tried again (`load_until_loaded`).
RETRY_S = 10.0


def _changed() -> None:
    """A type artifact was written: the next reader loads the definitions again."""
    global _stale
    _stale = True


def _mark_of(db: Any) -> Any:
    mark = getattr(getattr(db, "artifacts", None), "content_type_mark", None)
    try:
        return mark(TYPE_DEFINITION_CONTENT_TYPE) if mark is not None else None
    except Exception:
        return None


def _current() -> None:
    """Load the definitions again when a type artifact was written since they were loaded."""
    global _stale, _mark_read
    db = _store
    if db is None or getattr(_reloading, "on", False):
        return
    if not _stale and time.monotonic() - _mark_read >= MARK_S:
        _mark_read = time.monotonic()
        if _mark_of(db) != _mark:
            _stale = True
    if not _stale:
        return
    _stale = False
    _reloading.on = True
    try:
        from mantle.services.system_identity import system_acting_context
        with system_acting_context(scope="platform.types-load"):
            load_definitions(db)
    except Exception:
        _stale = True
        logger.warning("type offers: the type definitions did not reload; the last ones stand",
                       exc_info=True)
    finally:
        _reloading.on = False


@contextlib.contextmanager
def _reading():
    """The definitions, current (`_current`), held under the lock while a reader reads them."""
    _current()
    with _lock:
        yield


def _normalize(content_type: Any) -> str:
    ct = str(content_type or "").strip().lower()
    return ct.split(";", 1)[0].strip()


def validate_offer(offer: Any) -> List[str]:
    """The problems with an ``offer`` block; empty when it is well formed."""
    if offer is None:
        return []
    if not isinstance(offer, dict):
        return ["offer must be an object"]
    problems = []
    for key, paths in offer.items():
        if key not in OFFER_KEYS:
            problems.append(f"offer.{key} is not one of {', '.join(OFFER_KEYS)}")
        elif not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
            problems.append(f"offer.{key} must be a list of paths")
    return problems


#: What a type may declare its artifacts do when a create reaches them over an edge
#: (``on_create: {"does": <verb>}``); `services.on_create` runs the verb.
ON_CREATE_VERBS: Tuple[str, ...] = ("number", "create", "add")

#: What an ``on_update`` stamp writes into its field.
STAMPS: Tuple[str, ...] = ("caller", "time")


def validate_on_create(declared: Any) -> List[str]:
    """The problems with a type's own ``on_create`` block; empty when it is well formed."""
    if declared is None:
        return []
    if not isinstance(declared, dict):
        return ["on_create must be an object"]
    problems = []
    unknown = set(declared) - {"does"}
    if unknown:
        problems.append(f"on_create has unknown keys {', '.join(sorted(unknown))}")
    if declared.get("does") not in ON_CREATE_VERBS:
        problems.append(f"on_create.does must be one of {', '.join(ON_CREATE_VERBS)}")
    return problems


#: What an ``on_create`` stamp may set a field to: ``level``, the level the creating token speaks
#: at; ``token``, the hash of a bearer token issued once to the create (`on_create`).
ON_CREATE_STAMPS = frozenset({"level", "token"})
#: The fields a ``token`` stamp may name, each another field of the artifact: ``hint`` takes the
#: token's last four characters; ``acts`` names the actor the token acts as, ``reach`` the ids it
#: reaches, ``actions`` what it may do there, ``ends`` when it ends, ``seals_to`` the persona
#: the token is also answered sealed to, and ``sender`` the address the person's issuer verified
#: when they made it, sealed to them, which an invite sent with the token names its sender by.
TOKEN_FIELDS = ("hint", "acts", "reach", "actions", "ends", "seals_to", "sender")
#: A token's prefix: two to eight lower-case letters and an underscore, e.g. ``agk_``.
_TOKEN_PREFIX = re.compile(r"^[a-z]{2,8}_$")


#: The kinds of value a field may declare with ``type``.
FIELD_TYPES: Tuple[str, ...] = ("text", "int", "enum", "list", "reference")
#: The keys of a field that say what it holds.
TYPED_KEYS: Tuple[str, ...] = ("type", "required", "immutable", "values", "min", "max")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _typed_problems(name: str, rule: dict) -> List[str]:
    where, kind, problems = f"fields.{name}", rule.get("type"), []
    if kind is not None and kind not in FIELD_TYPES:
        problems.append(f"{where}.type is one of {', '.join(FIELD_TYPES)}")
    for flag in ("required", "immutable"):
        if flag in rule and not isinstance(rule[flag], bool):
            problems.append(f"{where}.{flag} must be true or false")
    values = rule.get("values")
    if values is not None and (kind != "enum" or not isinstance(values, list) or not values
                               or not all(isinstance(v, str) for v in values)):
        problems.append(f"{where}.values lists an enum's strings, on an enum field")
    elif kind == "enum" and values is None:
        problems.append(f"{where} is an enum and names its values")
    for bound in ("min", "max"):
        if rule.get(bound) is not None and (kind != "int" or not _is_int(rule[bound])):
            problems.append(f"{where}.{bound} must be a whole number, on an int field")
    if _is_int(rule.get("min")) and _is_int(rule.get("max")) and rule["min"] > rule["max"]:
        problems.append(f"{where}.min must not exceed max")
    return problems


def validate_shape(definition: Any) -> List[str]:
    """The problems with a definition's type-level ``closed`` and ``edges``; empty when well formed."""
    if not isinstance(definition, dict):
        return []
    problems = []
    if "closed" in definition and not isinstance(definition["closed"], bool):
        problems.append("closed must be true or false")
    if "retention_days" in definition and not (_is_int(definition["retention_days"])
                                               and definition["retention_days"] > 0):
        problems.append("retention_days must be a positive whole number of days")
    if "audience" in definition and definition["audience"] not in AUDIENCES:
        problems.append("audience must be one of " + ", ".join(AUDIENCES))
    if "secrets_used_by" in definition:
        from mantle.services.credential_sealing import USING_PERSONAS
        if definition["secrets_used_by"] not in USING_PERSONAS:
            problems.append("secrets_used_by must be one of " + ", ".join(USING_PERSONAS))
    edges = definition.get("edges")
    if edges is None:
        return problems
    if not isinstance(edges, dict):
        return problems + ["edges must be an object"]
    for label, targets in edges.items():
        if not isinstance(label, str) or not label.strip():
            problems.append("edges names each label")
        elif not isinstance(targets, list) or not all(isinstance(t, str) and t.strip() for t in targets):
            problems.append(f"edges.{label} must list the content types it may point to")
    return problems


#: The keys of a type's ``events`` block.
EVENTS_KEYS: Tuple[str, ...] = ("kinds", "subscribers")


def _non_empty_strings(value: Any) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(v, str) and v.strip() for v in value))


def validate_events(declared: Any) -> List[str]:
    """The problems with a type's ``events`` block; empty when it is well formed."""
    if declared is None:
        return []
    if not isinstance(declared, dict):
        return ["events must be an object"]
    problems = []
    unknown = set(declared) - set(EVENTS_KEYS)
    if unknown:
        problems.append(f"events has unknown keys {', '.join(sorted(unknown))}")
    if not _non_empty_strings(declared.get("kinds")):
        problems.append("events.kinds must list event names")
    if not _non_empty_strings(declared.get("subscribers")):
        problems.append("events.subscribers must list paths to principal ids")
    return problems


def validate_field_rules(fields: Any) -> List[str]:
    """The problems with a ``fields`` block; empty when it is well formed.

    A field may carry ``on_create: {"from_edge": <label>, "key": <field>?, "amount": <field>?,
    "to": <field>?, "limit": <field>?}``: on create its value comes from the artifact the creating
    collection's ``from_edge`` edge points to, as that artifact's type declares; ``key``, when
    named, receives a second value from it. For an ``add``, ``amount`` names this artifact's field
    holding what is added, and ``to`` and ``limit`` name the edged artifact's fields it is added
    to and bounded by. Or
    ``on_create: {"stamp": "level"}``: on create it is the level the creating token speaks at
    (``typed`` for a person's own token, ``agent`` for one acted by another). Or
    ``on_create: {"stamp": "token", "prefix": <prefix>,
    "hint"|"acts"|"reach"|"actions"|"ends"|"seals_to"|"sender": <field>}``: on create it is the hash of a bearer token issued once to the create (see
    `TOKEN_FIELDS`). A field may carry
    ``on_update: {"stamp": "caller" | "time", "when": <field>, "to": [<value>, ...]}``: an update
    that changes ``when`` sets it to the caller or the time; with ``to``, only an update that
    changes ``when`` to one of those values does."""
    if fields is None:
        return []
    if not isinstance(fields, dict):
        return ["fields must be an object"]
    problems = []
    for name, rule in fields.items():
        if not isinstance(rule, dict):
            problems.append(f"fields.{name} must be an object")
            continue
        problems += _typed_problems(name, rule)
        problems += _stamp_problems(name, rule.get("on_update"))
        on_create = rule.get("on_create")
        if on_create is None:
            continue
        where = f"fields.{name}.on_create"
        if not isinstance(on_create, dict):
            problems.append(f"{where} must be an object")
            continue
        if on_create.get("stamp") == "token":
            problems += _token_problems(name, where, on_create)
            continue
        if "stamp" in on_create:
            if set(on_create) != {"stamp"} or on_create["stamp"] not in ON_CREATE_STAMPS:
                problems.append(f"{where} stamps one of {', '.join(sorted(ON_CREATE_STAMPS))} "
                                "and names nothing else")
            continue
        unknown = set(on_create) - {"from_edge", "key", "amount", "to", "limit"}
        if unknown:
            problems.append(f"{where} has unknown keys {', '.join(sorted(unknown))}")
        edge = on_create.get("from_edge")
        if not isinstance(edge, str) or not edge.strip():
            problems.append(f"{where}.from_edge must name an edge")
        for named in ("key", "amount"):
            other = on_create.get(named)
            if other is not None and (not isinstance(other, str) or not other.strip()
                                      or other == name):
                problems.append(f"{where}.{named} must name another field")
        for named in ("to", "limit"):
            other = on_create.get(named)
            if other is not None and (not isinstance(other, str) or not other.strip()):
                problems.append(f"{where}.{named} must name a field of the edged artifact")
        if on_create.get("to") is not None and on_create.get("to") == on_create.get("limit"):
            problems.append(f"{where}.to and limit must name two fields")
    return problems


def _token_problems(name: str, where: str, rule: dict) -> List[str]:
    problems = []
    unknown = set(rule) - {"stamp", "prefix", *TOKEN_FIELDS}
    if unknown:
        problems.append(f"{where} has unknown keys {', '.join(sorted(unknown))}")
    prefix = rule.get("prefix")
    if not isinstance(prefix, str) or not _TOKEN_PREFIX.match(prefix):
        problems.append(f"{where}.prefix is two to eight lower-case letters and an underscore")
    for named in TOKEN_FIELDS:
        other = rule.get(named)
        if other is not None and (not isinstance(other, str) or not other.strip()
                                  or other == name):
            problems.append(f"{where}.{named} must name another field")
    return problems


def _stamp_problems(name: str, stamp: Any) -> List[str]:
    if stamp is None:
        return []
    where = f"fields.{name}.on_update"
    if not isinstance(stamp, dict):
        return [f"{where} must be an object"]
    problems = []
    unknown = set(stamp) - {"stamp", "when", "to"}
    if unknown:
        problems.append(f"{where} has unknown keys {', '.join(sorted(unknown))}")
    if stamp.get("stamp") not in STAMPS:
        problems.append(f"{where}.stamp must be one of {', '.join(STAMPS)}")
    when = stamp.get("when")
    if not isinstance(when, str) or not when.strip() or when == name:
        problems.append(f"{where}.when must name another field")
    to = stamp.get("to")
    if to is not None and (not isinstance(to, list) or not to
                           or not all(isinstance(v, (str, int, float, bool)) for v in to)):
        problems.append(f"{where}.to must be a non-empty list of values")
    return problems


# ── reading an artifact ──────────────────────────────────────────────────────────────────────

def _context_dict(artifact: Any) -> dict:
    ctx = getattr(artifact, "context", None)
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx) if ctx else {}
        except ValueError:
            return {}          # prose in `context` is provenance, not an offer (chunking.py)
    return ctx if isinstance(ctx, dict) else {}


def read_path(artifact: Any, path: str) -> Any:
    """The value at ``path`` in ``artifact``, or ``None``."""
    parts = [p for p in path.split(".") if p]
    if not parts:
        return None
    if parts[0] == "context":
        value: Any = _context_dict(artifact)
        parts = parts[1:]
    else:
        value = getattr(artifact, parts[0], None)
        parts = parts[1:]
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, (list, tuple)):
            # An index (`0`) or a slice (`1:`), as a describer's `field_source` path reads them
            # (`agience_chorus/sage/offer.py::_resolve_path`).
            try:
                if ":" in part:
                    a, _, b = part.partition(":")
                    value = list(value[(int(a) if a else None):(int(b) if b else None)])
                else:
                    value = value[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return value


def _strings(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for v in value:
            out.extend(_strings(v))
        return out
    text = str(value).strip()
    return [text] if text else []


def first_value(artifact: Any, paths: Iterable[str]) -> str:
    """The first non-empty value among ``paths``."""
    for path in paths:
        values = _strings(read_path(artifact, path))
        if values:
            return values[0]
    return ""


def all_values(artifact: Any, paths: Iterable[str]) -> List[str]:
    """Every non-empty value of every path, in order."""
    out: List[str] = []
    for path in paths:
        out.extend(_strings(read_path(artifact, path)))
    return out


# ── resolving a type's offer ─────────────────────────────────────────────────────────────────

def _lineage(content_type: str) -> List[str]:
    """``content_type``, the types it inherits (depth first), its major wildcard, then the root
    ``*/*`` (Artifact). An Agience or ``+json`` data type skips ``application/*`` (File), as Crystal
    and the web app resolve it. Walked once per type per definition set; read under the lock."""
    known = _lineages.get(content_type)
    if known is None:
        known = _lineages[content_type] = _walk_lineage(content_type)
    return known


def _walk_lineage(content_type: str) -> List[str]:
    seen: List[str] = []

    def walk(ct: str) -> None:
        if not ct or ct in seen:
            return
        seen.append(ct)
        for parent in (_definitions.get(ct) or {}).get("inherits") or []:
            walk(_normalize(parent))

    walk(content_type)
    if "/" in content_type:
        data = content_type.startswith("application/vnd.agience.") or content_type.endswith("+json")
        if not data:
            walk(content_type.split("/", 1)[0] + "/*")
    walk("*/*")
    return seen


def offer_of(content_type: Any) -> Dict[str, Tuple[str, ...]]:
    """The resolved offer for ``content_type``: each key from the nearest type declaring it."""
    ct = _normalize(content_type)
    resolved: Dict[str, Tuple[str, ...]] = {}
    with _reading():
        for link in _lineage(ct):
            declared = (_definitions.get(link) or {}).get("offer")
            if not _offer_valid.get(link):
                continue
            for key in OFFER_KEYS:
                if key not in resolved and key in declared:
                    resolved[key] = tuple(declared[key])
    for key in OFFER_KEYS:
        resolved.setdefault(key, DEFAULT_OFFER[key])
    return resolved


def _resolved(content_type: Any, kind: str, resolve: Any) -> Dict[str, dict]:
    """``resolve(ct)`` for ``content_type``, resolved once per definition set; a copy each call."""
    ct = _normalize(content_type)
    if not ct:
        return {}
    with _reading():
        got, generation = _resolved_rules.get((ct, kind)), _generation
    if got is None:
        got = resolve(ct)
        with _lock:
            if generation == _generation:
                _resolved_rules[(ct, kind)] = got
    return copy.deepcopy(got)


def _field_rules(content_type: Any, kind: str) -> Dict[str, dict]:
    """``{field: rule}`` of ``kind`` for ``content_type``: each field's rule from the nearest type
    in its lineage that declares the field. Empty for a type with none, the common case."""
    return _resolved(content_type, kind, lambda ct: _resolve_field_rules(ct, kind))


def _resolve_field_rules(content_type: Any, kind: str) -> Dict[str, dict]:
    ct = _normalize(content_type)
    if not ct:
        return {}
    resolved: Dict[str, Any] = {}
    with _reading():
        if not _definitions:
            return {}
        for link in _lineage(ct):
            declared = (_definitions.get(link) or {}).get("fields")
            if not _fields_valid.get(link):
                continue
            for name, rule in declared.items():
                if name not in resolved:
                    resolved[name] = rule.get(kind)
    return {name: dict(rule) for name, rule in resolved.items() if rule}


def typed_fields(content_type: Any) -> Dict[str, dict]:
    """``{field: {typed key: value}}`` for ``content_type``: each of a field's `TYPED_KEYS` from the
    nearest type in its lineage that declares that key. Empty for a type with none."""
    return _resolved(content_type, " typed", _resolve_typed_fields)


def _resolve_typed_fields(content_type: Any) -> Dict[str, dict]:
    ct = _normalize(content_type)
    if not ct:
        return {}
    resolved: Dict[str, dict] = {}
    with _reading():
        if not _definitions:
            return {}
        for link in _lineage(ct):
            declared = (_definitions.get(link) or {}).get("fields")
            if not _fields_valid.get(link):
                continue
            for name, rule in declared.items():
                got = resolved.setdefault(name, {})
                for key in TYPED_KEYS:
                    if key in rule and key not in got:
                        got[key] = copy.deepcopy(rule[key])
    return {name: rule for name, rule in resolved.items() if rule}


def _nearest(ct: str, key: str, valid: Any) -> Any:
    """The nearest ``key`` in ``ct``'s lineage that ``valid`` accepts; None when none does."""
    with _reading():
        for link in _lineage(ct):
            definition = _definitions.get(link) or {}
            if key in definition and valid(definition[key]):
                return definition[key]
    return None


def secrets_used_by(content_type: Any) -> Optional[str]:
    """The persona that uses the secrets an artifact of ``content_type`` names (``"secrets_used_by"``),
    from the nearest type in its lineage that names one a credential is sealed to; None when none
    does, and then no secret is released for it."""
    from mantle.services.credential_sealing import USING_PERSONAS

    ct = _normalize(content_type)
    return _nearest(ct, "secrets_used_by", lambda v: v in USING_PERSONAS) if ct else None


def closed(content_type: Any) -> bool:
    """Whether ``content_type`` refuses a field its lineage does not name (``"closed": true``)."""
    ct = _normalize(content_type)
    return bool(ct) and _nearest(ct, "closed", lambda v: isinstance(v, bool)) is True


def known_fields(content_type: Any) -> set:
    """Every field ``content_type``'s lineage names, in ``fields`` or ``context_schema``, and the
    keys every artifact carries: ``content_type``, ``title``, ``description`` and what the server
    writes (`mint_context.SERVER_OWNED_KEYS`)."""
    from mantle.services.mint_context import SERVER_OWNED_KEYS
    ct = _normalize(content_type)
    names = {"content_type", "title", "description", *SERVER_OWNED_KEYS}
    with _reading():
        for link in _lineage(ct):
            definition = _definitions.get(link) or {}
            for block in ("fields", "context_schema"):
                if isinstance(definition.get(block), dict):
                    names.update(definition[block])
    return names


def is_typed(content_type: Any) -> bool:
    """Whether a write of ``content_type`` is checked against what its type declares."""
    return bool(typed_fields(content_type)) or closed(content_type)


def _value_problem(name: str, rule: dict, value: Any) -> Optional[str]:
    kind = rule.get("type")
    if kind == "text" and not isinstance(value, str):
        return f"{name} must be text"
    if kind == "reference" and not isinstance(value, str):
        return f"{name} must name an artifact by its id"
    if kind == "list" and not isinstance(value, list):
        return f"{name} must be a list"
    if kind == "enum" and value not in (rule.get("values") or []):
        return f"{name} must be one of {', '.join(rule.get('values') or [])}"
    if kind == "int":
        if not _is_int(value):
            return f"{name} must be a whole number"
        if rule.get("min") is not None and value < rule["min"]:
            return f"{name} must be at least {rule['min']}"
        if rule.get("max") is not None and value > rule["max"]:
            return f"{name} must be at most {rule['max']}"
    return None


def _blank(value: Any) -> bool:
    return value in (None, "")


def context_problems(content_type: Any, ctx: Dict[str, Any],
                     stored: Optional[Dict[str, Any]] = None) -> List[str]:
    """What ``content_type`` refuses in a write of ``ctx``, each naming its field; empty when it
    accepts it. ``stored`` is the context an update replaces (None for a create): an update is
    checked on what it changes, so a field it leaves as it was stands as it was written."""
    rules, shut = typed_fields(content_type), closed(content_type)
    if not rules and not shut:
        return []
    update, before, problems = stored is not None, stored or {}, []
    if shut:
        known = known_fields(content_type)
        problems += [f"{name} is not a field of {_normalize(content_type)}" for name in ctx
                     if name not in known and not (update and name in before)]
    for name, rule in rules.items():
        value = ctx.get(name)
        if update and value == before.get(name):
            continue
        if _blank(value):
            if rule.get("required") and not (update and _blank(before.get(name))):
                problems.append(f"{name} is required")
            continue
        if rule.get("immutable") and update and not _blank(before.get(name)):
            problems.append(f"{name} does not change once set")
            continue
        problem = _value_problem(name, rule, value)
        if problem:
            problems.append(problem)
    return problems


def declares_edges() -> bool:
    """Whether any published type says which edges its artifacts may make."""
    with _reading():
        return any(isinstance(d.get("edges"), dict) for d in _definitions.values())


def edge_problem(source_type: Any, label: str, target_type: Any) -> Optional[str]:
    """Why an artifact of ``source_type`` may not make a ``label`` edge to one of ``target_type``,
    from the nearest type in its lineage that declares ``edges``; None when it may, or when no
    type in its lineage says. A ``label.sub`` edge is a ``label`` edge."""
    source = _normalize(source_type)
    allowed = _nearest(source, "edges", lambda v: isinstance(v, dict) and not validate_shape({"edges": v})) \
        if source else None
    if allowed is None:
        return None
    for name, targets in allowed.items():
        if label == name or label.startswith(name + "."):
            target = _normalize(target_type)
            with _reading():
                lineage = _lineage(target) if target else []
            if not targets or any(_normalize(t) in lineage for t in targets):
                return None
            return (f"a {label} edge from {source} points to {', '.join(targets)}, "
                    f"not {target or 'an untyped artifact'}")
    return f"{source} makes no {label} edge"


def on_create_rules(content_type: Any) -> Dict[str, dict]:
    """``{field: on_create rule}`` for ``content_type``."""
    return _field_rules(content_type, "on_create")


def on_update_rules(content_type: Any) -> Dict[str, dict]:
    """``{field: on_update stamp}`` for ``content_type``."""
    return _field_rules(content_type, "on_update")


def token_rule(content_type: Any) -> Optional[Tuple[str, dict]]:
    """``(field, rule)`` of ``content_type``'s ``token`` stamp, or None: a type issues at most one
    token, and the first field declaring one is it."""
    for name, rule in on_create_rules(content_type).items():
        if rule.get("stamp") == "token":
            return name, rule
    return None


def secret_fields(content_type: Any) -> set:
    """The fields ``content_type`` marks ``"secret": true``, from the nearest type in its lineage
    that declares each field."""
    ct = _normalize(content_type)
    if not ct:
        return set()
    resolved: Dict[str, bool] = {}
    with _reading():
        for link in _lineage(ct):
            declared = (_definitions.get(link) or {}).get("fields")
            if not isinstance(declared, dict):
                continue
            for name, rule in declared.items():
                if name not in resolved and isinstance(rule, dict):
                    resolved[name] = rule.get("secret") is True
    return {name for name, secret in resolved.items() if secret}


def defaults(content_type: Any) -> Dict[str, Any]:
    """``{field: default}`` from ``content_type``'s ``context_schema``: each field's ``default``
    from the nearest type in its lineage that declares the field. A type is the only place a
    field's default lives."""
    ct = _normalize(content_type)
    if not ct:
        return {}
    resolved: Dict[str, Any] = {}
    with _reading():
        for link in _lineage(ct):
            schema = (_definitions.get(link) or {}).get("context_schema")
            if not isinstance(schema, dict):
                continue
            for name, rule in schema.items():
                if name not in resolved and isinstance(rule, dict):
                    resolved[name] = rule
    return {name: copy.deepcopy(rule["default"]) for name, rule in resolved.items()
            if "default" in rule}


def on_create_does(content_type: Any) -> Optional[str]:
    """The verb ``content_type`` declares for a create that reaches one of its artifacts over an
    edge, from the nearest type in its lineage that declares one; ``None`` when none does."""
    ct = _normalize(content_type)
    if not ct:
        return None
    with _reading():
        for link in _lineage(ct):
            declared = (_definitions.get(link) or {}).get("on_create")
            if declared is not None and not validate_on_create(declared):
                return declared["does"]
    return None


def retention_days(content_type: Any) -> Optional[int]:
    """How many days an artifact of ``content_type`` is kept from its creation before the expiry run
    erases it (``"retention_days": N``, a positive integer), from the nearest type in its lineage
    that declares it; None when none does (`services.retention`)."""
    ct = _normalize(content_type)
    if not ct:
        return None
    return _nearest(ct, "retention_days", lambda v: _is_int(v) and v > 0)


#: Who a type's artifacts are for (``"audience"`` in its definition).
AUDIENCES: Tuple[str, ...] = ("person", "platform")


def audience(content_type: Any) -> Optional[str]:
    """``person`` or ``platform`` from the nearest type in ``content_type``'s lineage that declares
    an audience; None when none does."""
    ct = _normalize(content_type)
    if not ct:
        return None
    return _nearest(ct, "audience", lambda v: v in AUDIENCES)


def audiences_declared() -> bool:
    """Whether any loaded definition declares an audience. A node whose types declare none has no
    answer to give, so recall leaves its results as they are."""
    with _reading():
        return any("audience" in d for d in _definitions.values())


def offers() -> List[Dict[str, Any]]:
    """Each loaded type with its label and audience, for the app's create list and Type filter."""
    out = []
    for ct in known_types():
        with _reading():
            definition = _definitions.get(ct) or {}
        ui = definition.get("ui") if isinstance(definition.get("ui"), dict) else {}
        out.append({"content_type": ct, "label": ui.get("label") or definition.get("description"),
                    "audience": audience(ct)})
    return out


def known_types() -> List[str]:
    """Every content type a definition is loaded for."""
    with _reading():
        return sorted(_definitions)


@functools.lru_cache(maxsize=1)
def own_readable_types() -> frozenset:
    """The types Mantle itself reads before any person's key is issued: issuers at token
    verification, anchors and crosswalks at recall routing, subscriptions on the delivery paths,
    and sharing zones inside the create of every other artifact (`services.zones`).
    Their context is configuration on a shard that holds no published definition of them, as a
    shard that runs no Crystal holds none."""
    from mantle.entities.subscription import SUBSCRIPTION_CONTENT_TYPE
    from mantle.search.anchors.crosswalk_artifact import CROSSWALK_CONTENT_TYPE
    from mantle.services.bootstrap_types import ANCHOR_CONTENT_TYPE
    from mantle.services.issuers import ISSUER_CONTENT_TYPE
    from mantle.services.zones import ZONE
    return frozenset({ISSUER_CONTENT_TYPE, ANCHOR_CONTENT_TYPE, CROSSWALK_CONTENT_TYPE,
                      SUBSCRIPTION_CONTENT_TYPE, ZONE})


def readable_context(content_type: Any) -> bool:
    """Whether ``content_type`` declares its context platform configuration, kept in the open with
    its title alone sealed (``"readable_context": true``), from the nearest type in its lineage that
    declares it. With no declaration in its lineage, one of Mantle's own configuration types
    (`own_readable_types`) is readable."""
    ct = _normalize(content_type)
    if not ct:
        return False
    with _reading():
        lineage = _lineage(ct)
        for link in lineage:
            declared = (_definitions.get(link) or {}).get("readable_context")
            if isinstance(declared, bool):
                return declared
    own = own_readable_types()
    return any(link in own for link in lineage)


def events_of(content_type: Any) -> Optional[dict]:
    """The ``events`` block for ``content_type``, whole from the nearest type in its lineage that
    declares a well-formed one; None for a type with none, the common case."""
    ct = _normalize(content_type)
    if not ct:
        return None
    with _reading():
        if not _definitions:
            return None
        for link in _lineage(ct):
            declared = (_definitions.get(link) or {}).get("events")
            if declared is not None and not validate_events(declared):
                return copy.deepcopy(declared)
    return None


def default_subscribers(artifact: Any, event_name: str) -> Tuple[str, ...]:
    """The principal ids that hear ``event_name`` from ``artifact`` without a subscribe call:
    the values of its type's ``events.subscribers`` paths when the name matches one of its
    ``events.kinds``. ``artifact`` is an entity or its plaintext dict. Empty when the type
    declares no events or the name matches none."""
    view = SimpleNamespace(**artifact) if isinstance(artifact, dict) else artifact
    declared = events_of(read_path(view, "content_type") or read_path(view, "context.content_type"))
    if not declared or not any(fnmatch.fnmatchcase(event_name, k) for k in declared["kinds"]):
        return ()
    return tuple(dict.fromkeys(all_values(view, declared["subscribers"])))


def _validate_workflow(declared: Any) -> List[str]:
    from mantle.services.workflow import validate_workflow
    return validate_workflow(declared)


def load_error() -> Optional[str]:
    """Why the definitions are not loaded, or None when they are."""
    return _load_error


def set_definitions(definitions: Dict[str, dict]) -> None:
    """Replace the in-memory definitions (startup load and tests). They are then the ones known,
    and no store is watched until `load_definitions` reads one."""
    global _load_error, _store, _generation
    with _lock:
        _load_error = None
        _store = None
        _generation += 1
        _definitions.clear()
        _definitions.update({_normalize(k): v for k, v in definitions.items() if _normalize(k)})
        _lineages.clear()
        _resolved_rules.clear()
        _fields_valid.clear()
        _offer_valid.clear()
        for ct, definition in _definitions.items():
            fields, offer = (definition or {}).get("fields"), (definition or {}).get("offer")
            _fields_valid[ct] = isinstance(fields, dict) and not validate_field_rules(fields)
            _offer_valid[ct] = isinstance(offer, dict) and not validate_offer(offer)


# ── the store ────────────────────────────────────────────────────────────────────────────────

def _system_principal_id() -> Optional[str]:
    try:
        from mantle.services.peer_signing import get_system_principal_id
        return get_system_principal_id()
    except Exception:
        return None


def _stored(db: Any, system_id: str) -> List[Tuple[Any, dict]]:
    from mantle.db import backend as db_store
    out = []
    for art in db_store.list_live_artifacts_by_context_content_type(
            db, TYPE_DEFINITION_CONTENT_TYPE, created_by=system_id):
        out.append((art, _context_dict(art)))
    return out


#: The source Crystal publishes its own builtin types under. A persona that registers the same
#: content type takes precedence, as it does in Crystal's registry (`TypeRegistry.resolve`).
BUILTIN_SOURCE = "crystal"


def published(db: Any) -> Dict[str, List[dict]]:
    """Every definition stored on this node, by the server that published it: what `publish`
    takes, server by server, to give another node the same types (a home node at enrolment,
    `services.home_enrol`). {} when the system principal is unknown."""
    system_id = _system_principal_id()
    if db is None or not system_id:
        return {}
    out: Dict[str, List[dict]] = {}
    for _art, ctx in _stored(db, system_id):
        definition = ctx.get("definition")
        if isinstance(definition, dict) and _normalize(ctx.get("target_content_type")):
            out.setdefault(str(ctx.get("source") or BUILTIN_SOURCE), []).append(definition)
    return out


def load_definitions(db: Any) -> int:
    """Load every published definition from the store. Returns how many types are defined."""
    system_id = _system_principal_id()
    if db is None or not system_id:
        raise RuntimeError("the system principal is unknown, so the stored definitions cannot be read")
    found: Dict[str, dict] = {}
    from_builtin: set = set()
    for _art, ctx in _stored(db, system_id):
        target = _normalize(ctx.get("target_content_type"))
        if not target or not isinstance(ctx.get("definition"), dict):
            continue
        builtin = ctx.get("source") == BUILTIN_SOURCE
        if target in found and builtin and target not in from_builtin:
            continue                       # a persona's definition outranks the builtin
        found[target] = ctx["definition"]
        if builtin:
            from_builtin.add(target)
        else:
            from_builtin.discard(target)
    from mantle.services.workflow import queue_of
    before = {ct: queue_of(ct) for ct in list(_definitions)}
    set_definitions(found)
    _watch(db)
    logger.info("type offers: %d type definition(s) loaded", len(found))
    _resync_queues(db, {ct for ct in set(before) | set(found) if queue_of(ct) != before.get(ct)})
    _arm_stays(db, found)
    return len(found)


def _watch(db: Any) -> None:
    """Keep the definitions in step with `db`: its write path tells `_changed` of each type
    artifact written, and its mark of the type is the one they were read at."""
    global _store, _mark, _mark_read
    from mantle.db import vertex
    vertex.on_commit_of(TYPE_DEFINITION_CONTENT_TYPE, _changed)
    _store, _mark, _mark_read = db, _mark_of(db), time.monotonic()


def load_until_loaded(db: Any, every: Optional[float] = None) -> bool:
    """Load the definitions as the system principal. On a failure the reason is kept
    (`load_error`) and a daemon thread tries again every `every` seconds until a load succeeds.
    Returns whether this first load succeeded."""
    global _load_error

    def attempt() -> bool:
        global _load_error
        try:
            from mantle.services.system_identity import system_acting_context
            with system_acting_context(scope="platform.types-load"):
                load_definitions(db)
            return True
        except Exception as exc:
            with _lock:
                _load_error = str(exc) or type(exc).__name__
            logger.warning("type offers: the type definitions did not load (%s); every write that "
                           "checks a type's rules is refused until they do", _load_error,
                           exc_info=True)
            return False

    if attempt():
        return True
    wait = RETRY_S if every is None else every

    def retry() -> None:
        stop = threading.Event()
        while not stop.wait(wait):
            if attempt():
                logger.info("type offers: the type definitions loaded on a retry")
                return
    threading.Thread(target=retry, name="type-definitions-retry", daemon=True).start()
    return False


def _arm_stays(db: Any, content_types: Iterable[str]) -> None:
    """Arm the workflow `stays` rules of each type on the artifacts already in their state
    (`workflow.arm_existing`), for a type whose rules changed since they were last armed."""
    from mantle.services.workflow import arm_existing
    for ct in sorted(content_types):
        try:
            armed = arm_existing(db, ct)
        except Exception:
            logger.warning("type offers: the stays rules of %s could not be armed", ct, exc_info=True)
            continue
        if armed:
            logger.info("type offers: %d %s artifact(s) armed by the type's stays rules", armed, ct)


def _resync_queues(db: Any, content_types: Iterable[str]) -> None:
    """Re-queue the artifacts of each type whose workflow queue changed (`resync_tasks`), so
    artifacts written before a type declared or dropped its queue are queued as later ones are."""
    resync = getattr(getattr(db, "artifacts", None), "resync_tasks", None)
    if resync is None:
        return
    for ct in sorted(content_types):
        try:
            moved = resync(ct)
        except Exception:
            logger.warning("type offers: the queue of %s could not be resynced", ct, exc_info=True)
            continue
        if moved:
            logger.info("type offers: %d %s artifact(s) re-queued by the type's workflow", moved, ct)


def publish(db: Any, server: str, definitions: List[dict]) -> Dict[str, Any]:
    """Store ``server``'s definitions, replacing what it published before.

    A definition that is unchanged is left alone. One the server no longer publishes is archived.
    Returns ``{"stored", "unchanged", "archived", "refused", "offer_changed"}``, where
    ``offer_changed`` lists the content types whose resolved offer moved, so their artifacts can
    be indexed again.
    """
    from mantle.db import backend as db_store
    from mantle.entities.artifact import Artifact

    system_id = _system_principal_id()
    if not system_id:
        from mantle.services.acting_principal import SystemPrincipalUnavailable
        raise SystemPrincipalUnavailable("system principal unavailable — cannot own type artifacts")

    wanted: Dict[str, dict] = {}
    refused: Dict[str, List[str]] = {}
    for definition in definitions:
        if not isinstance(definition, dict):
            continue
        target = _normalize(definition.get("content_type"))
        if not target:
            continue
        problems = (validate_offer(definition.get("offer"))
                    + validate_field_rules(definition.get("fields"))
                    + validate_shape(definition)
                    + validate_on_create(definition.get("on_create"))
                    + validate_events(definition.get("events"))
                    + _validate_workflow(definition.get("workflow")))
        if problems:
            refused[target] = problems
            continue
        wanted[target] = definition

    # Keyed by (source, type): two servers may define one type, and each replaces only its own.
    stored: Dict[Tuple[str, str], Tuple[Any, dict]] = {}
    for art, ctx in _stored(db, system_id):
        target = _normalize(ctx.get("target_content_type"))
        if target:
            stored[(str(ctx.get("source") or ""), target)] = (art, ctx)

    # Every known type, not only this server's: a type inherits keys it does not declare, so a
    # change to `text/*` moves `text/markdown` too. A wildcard in the result stands for every
    # type under it, declared or not.
    before = {ct: offer_of(ct) for ct in set(wanted) | {t for _s, t in stored}}

    counts = {"stored": 0, "unchanged": 0, "archived": 0}
    for target, definition in wanted.items():
        ctx = {"content_type": TYPE_DEFINITION_CONTENT_TYPE, "target_content_type": target,
               "definition": definition, "source": server}
        existing = stored.get((server, target))
        if existing is not None:
            art, old = existing
            if old.get("definition") == definition:
                counts["unchanged"] += 1
                continue
            art.context = json.dumps(ctx)
            art.modified_by = system_id
            db_store.update_artifact(db, art)
        else:
            db_store.create_artifact(db, Artifact(
                id=str(uuid.uuid4()), collection_id="", state="live",
                created_by=system_id, modified_by=system_id, context=json.dumps(ctx),
                content_type=TYPE_DEFINITION_CONTENT_TYPE, name=target,
            ))
        counts["stored"] += 1

    for (source, target), (art, _ctx) in stored.items():
        if source == server and target not in wanted:
            # Written directly: `archive_artifact` asks for a grant on a parent collection, and a
            # type artifact has none.
            art.state = "archived"
            art.modified_by = system_id
            db_store.update_artifact(db, art)
            counts["archived"] += 1

    load_definitions(db)
    changed = sorted(ct for ct, offer in before.items() if offer_of(ct) != offer)
    logger.info("type offers: %s published %d, unchanged %d, archived %d, refused %d",
                server, counts["stored"], counts["unchanged"], counts["archived"], len(refused))
    return {**counts, "refused": refused, "offer_changed": changed}


__all__ = [
    "BUILTIN_SOURCE", "DEFAULT_OFFER", "EVENTS_KEYS", "OFFER_KEYS", "ON_CREATE_VERBS", "STAMPS",
    "all_values", "default_subscribers", "events_of", "first_value", "load_definitions", "offer_of", "on_create_does",
    "on_create_rules", "on_update_rules", "publish", "read_path", "set_definitions",
    "validate_events", "validate_field_rules", "validate_offer", "validate_on_create",
]
