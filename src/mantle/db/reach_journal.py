"""Changes to reach, journaled for an authority to co-sign. Stdlib only: this is on the embeddable
surface, and with no authority installed it does nothing (except under threshold custody, below).

The store records every change that affects who reaches what, at the layer every writer goes
through, inside the write transaction that makes it:

    grant        a grant document written (created, updated, revoked) or deleted
                 (`vertex._write_row`, `vertex.delete_artifact`)
    edge.add     a `contains` edge added, or its origin flag or `propagate` mask changed
                 (`edge._add_one`: every edge writer, including the creation edge the vertex
                 store writes for an artifact placed in a collection, and mesh consume)
    edge.remove  a `contains` edge retired (`edge._retire_edge_row`: every edge delete, and the
                 edges a vertex delete takes with it)

and the oracle submits `root` (a key principal and its origin root) before it stores a new key.

Recorded changes are submitted when the outermost write transaction is about to commit
(`seq.LatticeConn.write` calls `flush`), in the order they were made. A refusal raises
`ReachChangeRefused` there, and the transaction rolls back: nothing the authority refused is
written. If an entry was co-signed and the transaction then fails (a later entry refused, or the
commit itself failing), each co-signed widening entry is withdrawn by a compensating narrowing
entry (`compensate`), so the authority never holds reach the store does not.

Each receipt (the authority's co-signature: `seq`, `entry_hash`, `signature`, `kid`) is written in
the same transaction into the row it co-signs (`put_receipt`): the `authority` field of a grant's
document, and of a containment edge's props. It travels with the row, and any node verifies it
against the authority's public keys. A row deleted takes its receipt with it. A receipt is named
by its row's key (`grant:<id>`, `edge:<src> <dst>`), and read with `receipt_of_row`.
The highest ledger head a receipt has named is kept as a cursor in `seq_counter`
(`ledger:head`, `cursor`): a receipt naming a lower head means the authority's ledger went backwards
(truncated, or restored from an older copy), and the change is refused.

A withdrawal the authority did not take leaves it holding reach the store does not, and a
confirmation it did not hear leaves an entry withdrawable. Neither is kept in a table here: each is
held in this process and retried before the next change (the inverse is a narrowing, which the
system principal may make), and `reconcile` finds them again from Origin's own list of this
service's unconfirmed entries, judged by the row here, at startup and on the feed interval. Under
threshold custody no further change to reach is written while a withdrawal is owed.

Under threshold custody (`MANTLE_MASTER_KEY_CUSTODY=threshold`) a change to reach with no authority
installed is refused here, at the store, whatever wrote it. Elsewhere, with none installed, nothing
is sent.

Entries hold structure only: ids, the CRUDEASIO actions a grant's flags carry, effect, state,
expiry, an invite's target digest and claim limit, and the edge's mask. Never a name, note, label,
address or content.
"""
from __future__ import annotations

import contextvars
import re
import json
import logging
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterator, List, Optional, Tuple

from mantle.attenuation import ACTIONS, TOP, Mask
from mantle.db.backoff import Backoff

__all__ = [
    "ReachChangeRefused", "install", "uninstall", "installed", "submit", "suspended", "proof",
    "record", "begin", "flush", "end", "abort", "compensate", "receipt_of_row", "due",
    "retry_due", "reconcile",
    "grant_entry", "edge_entry", "unedge_entry", "root_entry", "propagate_of", "target_digest",
    "GRANT_CT", "CONTAINS",
]

_log = logging.getLogger(__name__)

GRANT_CT = "application/vnd.agience.grant+json"
CONTAINS = "contains"


class ReachChangeRefused(PermissionError):
    """The authority refused this change to reach (or could not be asked, where that refuses);
    the store has not written it."""


#: `fn(entry, *, proof=None, compensates=None) -> receipt | None`
_authority: Optional[Callable[..., Optional[dict]]] = None
_suspended: contextvars.ContextVar[bool] = contextvars.ContextVar("reach_journal_suspended",
                                                                  default=False)
_proof: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("reach_journal_proof",
                                                                        default=None)
_txn = threading.local()
#: The submission batch: one operation's changes, co-signed together. The authority issues the
#: batch id with the first receipt and the operation carries it after (a caller-chosen name means
#: nothing to it); a creation's own grant is accepted only in the batch that creates it.
_batch: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("reach_journal_batch",
                                                                        default=None)


@contextmanager
def batch() -> Iterator[dict]:
    """One operation's changes to reach go to the authority as one batch (a creation and its
    creation grant). Nested calls join the outer batch. Yields the holder of the id the
    authority issues."""
    current = _batch.get()
    if current is not None:
        yield current
        return
    token = _batch.set({"id": None})
    try:
        yield _batch.get()
    finally:
        _batch.reset(token)


def install(fn: Callable[..., Optional[dict]]) -> None:
    """Install the authority changes to reach go to; what was owed to another is dropped."""
    global _authority
    _authority = fn
    _forget_owed()


def uninstall() -> None:
    global _authority
    _authority = None
    _forget_owed()


def _forget_owed() -> None:
    with _owed_lock:
        _owed.clear()
        _owed_withdrawals.clear()
        _retrying.clear()


def installed() -> bool:
    return _authority is not None


def required() -> bool:
    """Under threshold custody every change to reach must be co-signed."""
    return (os.getenv("MANTLE_MASTER_KEY_CUSTODY") or "").strip().lower() == "threshold"


@contextmanager
def suspended() -> Iterator[None]:
    """Write without journaling: only for a pass that writes back what the authority already
    holds (the bootstrap's receipts)."""
    token = _suspended.set(True)
    try:
        yield
    finally:
        _suspended.reset(token)


@contextmanager
def proof(**evidence) -> Iterator[None]:
    """Evidence the authority checks for the next entries and does not store: an invite claim's
    token (`invite_id`, `token`)."""
    token = _proof.set(dict(evidence))
    try:
        yield
    finally:
        _proof.reset(token)


def _call(entry: dict, **kw) -> Optional[dict]:
    if _authority is None:
        if required():
            raise ReachChangeRefused(
                f"a {entry.get('kind')} change to reach under threshold custody needs the "
                f"authority ledger, and none is installed in this process; nothing is written")
        return None
    holder = _batch.get()
    if "batch" not in kw:
        kw["batch"] = holder["id"] if holder else None
    answer = _authority(entry, proof=_proof.get(), **kw)
    if holder is not None and answer and answer.get("batch") and holder["id"] is None \
            and kw.get("compensates") is None:
        holder["id"] = answer["batch"]          # the batch the authority issued
    return answer


def submit(entry: dict) -> Optional[dict]:
    """Submit one entry now, outside any store transaction (the oracle's `root`). The caller
    confirms it (`confirm_submitted`) once the write it was made for has landed."""
    if _suspended.get():
        return None
    return _call(entry)


def confirm_submitted(entry: dict, receipt: Optional[dict], db=None) -> None:
    """Tell the authority the write a `submit`ted entry was made for landed. No store transaction
    carries it, so no commit confirms it: without this it stays withdrawable and on the
    operator's unconfirmed list. One the authority does not hear is held as owed and told again
    (`confirm`); after a restart `reconcile` finds it on Origin's list."""
    if receipt:
        confirm([(entry, receipt)])          # Origin is asked with no store lock held


#: Owed to the authority, held in this process and retried before the next change: seqs whose
#: confirmation it did not hear, and withdrawals it did not take (`{seq: inverse entry}`). A
#: restart loses neither: `reconcile` reads them back from Origin's list of unconfirmed entries.
_owed: set = set()
_owed_withdrawals: dict = {}
_owed_lock = threading.Lock()
#: Owed withdrawals whose retry failed, by seq: the background reconcile tries each again after its
#: wait (`Backoff`), and its failure is said once each time what stops it changes, so a withdrawal
#: that cannot be co-signed (no key for background work, Origin down) costs one line, not one per
#: feed interval. A retry before a change, or at startup, is made at once.
_retrying = Backoff()


# -- the transaction --------------------------------------------------------------------------

def _stack() -> list:
    st = getattr(_txn, "stack", None)
    if st is None:
        st = _txn.stack = []
    return st


def begin() -> None:
    """A write transaction opens (one per connection; two connections can nest on a thread)."""
    _stack().append({"pending": [], "done": []})


def end() -> None:
    st = _stack()
    if st:
        st.pop()


def abort(conn=None) -> None:
    """The transaction failed: withdraw whatever it had co-signed. `conn` (autocommit, outside the
    rolled-back transaction) records any withdrawal the authority did not take."""
    st = _stack()
    if st:
        done, st[-1]["done"] = st[-1]["done"], []
        compensate(done, conn)


def record(entry: dict, receipt_key: str) -> None:
    """Record a change made in the open write transaction; submitted at `flush`."""
    if _suspended.get():
        return
    st = _stack()
    if not st:                                # no transaction is collecting: submit at once
        _call(entry)
        return
    st[-1]["pending"].append((entry, receipt_key))


def is_suspended() -> bool:
    return bool(_suspended.get())


def take_pending() -> List[tuple]:
    """The changes this transaction recorded, `[(entry, receipt_key)]`, taken from it."""
    st = _stack()
    if not st:
        return []
    pending, st[-1]["pending"] = st[-1]["pending"], []
    return pending


def cosign(pending: List[tuple], conn=None) -> List[tuple]:
    """Submit recorded changes with no lock held; `[(entry, receipt, receipt_key)]`. A refusal
    withdraws what was already co-signed and raises."""
    done: List[tuple] = []
    try:
        with batch():                       # a transaction outside an operation is its own batch
            for entry, key in pending:
                receipt = _call(entry)
                done.append((entry, receipt, key))
    except BaseException:
        compensate([(e, r) for e, r, _k in done], conn)
        raise
    return done


def write_receipts(cur, done: List[tuple]) -> None:
    """Write the receipts of co-signed changes with `cur`, in the transaction that writes them.
    Raises `ReachChangeRefused` when a receipt names a ledger head lower than one seen."""
    for entry, receipt, key in done:
        _check_head(cur, receipt)
        _keep_receipt(cur, entry, receipt, key)


def flush(cur) -> List[tuple]:
    """Submit what this transaction recorded, write the receipts with `cur`, and return
    `[(entry, receipt)]`. Raises `ReachChangeRefused` (after compensating anything already
    co-signed) when one is refused."""
    st = _stack()
    frame = st[-1] if st else {"pending": [], "done": []}
    pending, frame["pending"] = frame["pending"], []
    done: List[tuple] = frame["done"]
    if pending and _authority is not None:
        retry_due(cur)
        if required() and due(cur):
            raise ReachChangeRefused(
                "a withdrawal the authority has not taken is outstanding; under threshold "
                "custody no change to reach is written until it clears")
    try:
        for entry, key in pending:
            receipt = _call(entry)
            done.append((entry, receipt))   # co-signed: withdrawn if anything below refuses
            _check_head(cur, receipt)
            _keep_receipt(cur, entry, receipt, key)
    except BaseException:
        # The transaction rolls back; `abort(conn)` then withdraws what was co-signed, and records
        # any withdrawal Origin does not take.
        if not st:
            compensate(done)
        raise
    return list(done)


def _keep_receipt(cur, entry: dict, receipt: Optional[dict], key: str) -> None:
    """Keep a co-signed change's receipt in its row. A delete's row is gone, and its receipt with
    it."""
    gone = entry["kind"] == "edge.remove" or (entry["kind"] == "grant"
                                              and entry["state"] == "deleted")
    if not gone and receipt:
        put_receipt(cur, key, receipt, kind=entry["kind"])


#: The field of a grant's document, a containment edge's props, and a key principal's key
#: artifact's document, that holds its receipt.
RECEIPT_FIELD = "authority"
#: The key artifact whose document carries a key principal's origin-root receipt (`root:<id>`): the
#: artifact that makes it a key principal (`cosign_authority._key_principals`).
KEY_PREFIX = "master-key:"
_RECEIPT_KEYS = ("seq", "entry_hash", "signature", "kid")


def _receipt_value(receipt: dict) -> dict:
    return {k: receipt.get(k) for k in _RECEIPT_KEYS}


def _edge_of(cur, key: str):
    src, _, dst = key[len("edge:"):].partition(" ")
    return cur.execute(
        "SELECT edge_key, force, propagate, is_origin, order_key, props, _leaf FROM edge "
        "WHERE src = ? AND dst = ? AND label = ?", (src, dst, CONTAINS)).fetchone()


def put_receipt(cur, key: str, receipt: dict, kind: Optional[str] = None) -> bool:
    """Write ``receipt`` into the row ``key`` names, with ``cur``, in the open transaction: a
    grant's document, a key principal's key artifact's document (`root:<id>`, `KEY_PREFIX`), or a
    containment edge's props, whose share of its merkle leaf is moved to match
    (`edge._edge_row_content`); a vertex's leaf keys on its id and seq alone. Says whether it was
    written."""
    value = _receipt_value(receipt)
    vertex = _vertex_of(key)
    if vertex is not None:
        cur.execute("UPDATE vertex SET doc = json_set(doc, '$.%s', json(?)) WHERE id = ?"
                    % RECEIPT_FIELD, (json.dumps(value), vertex))
        return cur.rowcount > 0
    if not key.startswith("edge:"):
        return False
    row = _edge_of(cur, key)
    if row is None:
        return False
    from mantle.db import constants as K
    from mantle.db import seq as _seq
    from mantle.db.edge import _edge_row_content
    names = ("edge_key", "force", "propagate", "is_origin", "order_key", "props", "_leaf")
    old = dict(zip(names, row))
    blob = json.loads(old["props"]) if old["props"] else {}
    if blob.get(RECEIPT_FIELD) == value:
        return True
    blob[RECEIPT_FIELD] = value
    new = {**old, "props": json.dumps(blob)}
    edge_key = bytes(old["edge_key"])
    _seq.xor_leaf(cur, old["_leaf"], K.edge_hash(edge_key, _edge_row_content(old)))
    _seq.xor_leaf(cur, old["_leaf"], K.edge_hash(edge_key, _edge_row_content(new)))
    cur.execute("UPDATE edge SET props = ? WHERE edge_key = ?", (new["props"], old["edge_key"]))
    return True


def _vertex_of(key: str) -> Optional[str]:
    """The id of the vertex whose document carries the receipt ``key`` names, or None for an edge."""
    if key.startswith("grant:"):
        return key[len("grant:"):]
    if key.startswith("root:"):
        return KEY_PREFIX + key[len("root:"):]
    return None


def receipt_of_row(conn, key: str) -> Optional[dict]:
    """The receipt the row ``key`` names carries, or None."""
    vertex = _vertex_of(key)
    if vertex is not None:
        r = conn.execute("SELECT json_extract(doc, '$.%s') FROM vertex WHERE id = ?"
                         % RECEIPT_FIELD, (vertex,)).fetchone()
    elif key.startswith("edge:"):
        src, _, dst = key[len("edge:"):].partition(" ")
        r = conn.execute("SELECT json_extract(props, '$.%s') FROM edge WHERE src = ? AND dst = ? "
                         "AND label = ?" % RECEIPT_FIELD, (src, dst, CONTAINS)).fetchone()
    else:
        return None
    if r is None or not r[0]:
        return None
    got = json.loads(r[0]) if isinstance(r[0], str) else r[0]
    return got if isinstance(got, dict) and got.get("seq") is not None else None


def receipt_keys(conn) -> set:
    """The keys of every row that carries a receipt: what the authority has co-signed already."""
    grants = conn.execute(
        "SELECT id FROM vertex WHERE ct = ? AND json_extract(doc, '$.%s.seq') IS NOT NULL"
        % RECEIPT_FIELD, (GRANT_CT,)).fetchall()
    edges = conn.execute(
        "SELECT src, dst FROM edge WHERE label = ? AND json_extract(props, '$.%s.seq') IS NOT NULL"
        % RECEIPT_FIELD, (CONTAINS,)).fetchall()
    roots = conn.execute(
        "SELECT id FROM vertex WHERE id >= ? AND id < ? AND json_extract(doc, '$.%s.seq') IS NOT NULL"
        % RECEIPT_FIELD, (KEY_PREFIX, KEY_PREFIX[:-1] + chr(ord(KEY_PREFIX[-1]) + 1))).fetchall()
    return ({"grant:%s" % r[0] for r in grants} | {"edge:%s %s" % (r[0], r[1]) for r in edges}
            | {"root:%s" % r[0][len(KEY_PREFIX):] for r in roots})


_HEAD = "ledger:head"


def cursor(c, name: str) -> Optional[Tuple[int, Optional[str]]]:
    """A ledger cursor kept in `seq_counter` (the row named ``name``): its seq and the hash of the
    entry it stands on, or None before the first."""
    r = c.execute("SELECT last_seq, head FROM seq_counter WHERE origin = ?", (name,)).fetchone()
    return (int(r[0]), r[1]) if r is not None else None


def put_cursor(cur, name: str, seq: int, head: Optional[str] = None) -> None:
    """Move the ledger cursor ``name`` to ``seq``, standing on the entry hashed ``head``."""
    cur.execute("INSERT INTO seq_counter(origin, last_seq, head) VALUES(?, ?, ?) "
                "ON CONFLICT(origin) DO UPDATE SET last_seq = excluded.last_seq, "
                "head = excluded.head", (name, int(seq), head))


def _check_head(cur, receipt: Optional[dict]) -> None:
    """Keep the highest ledger head a receipt named; refuse one that names a lower head."""
    head = (receipt or {}).get("head_seq")
    if head is None:
        return
    r = cursor(cur, _HEAD)
    seen = r[0] if r is not None else None
    if seen is not None and int(head) < int(seen):
        raise ReachChangeRefused(
            f"the authority's ledger head went backwards, from {seen} to {head}: its ledger may "
            f"have been truncated or restored from an older copy; nothing is written")
    if seen is None or int(head) > int(seen):
        put_cursor(cur, _HEAD, int(head))


def _inverse(entry: dict) -> Optional[dict]:
    if entry["kind"] == "edge.add":
        return unedge_entry(entry["src"], entry["dst"])
    if entry["kind"] == "grant" and entry["state"] not in ("deleted", "retired"):
        return {**entry, "state": "retired"}
    return None


def compensate(done: List[tuple], conn=None) -> None:
    """Withdraw co-signed widening entries whose write did not commit: an added edge is removed,
    a put grant is retired. Narrowing entries need nothing: the authority is then narrower than
    the store, which refuses rather than grants. A withdrawal the authority does not take is held
    as owed (`due`) and retried; `conn` reads this store's receipts to tell a superseded one."""
    if _authority is None:
        return
    for entry, receipt in reversed(done):
        if not receipt or receipt.get("seq") is None:
            continue
        if receipt.get("outcome") == "unchanged":
            continue                 # it names an older entry, not one this write made
        inverse = _inverse(entry)
        if inverse is None:
            continue
        try:
            _authority(inverse, proof=None, compensates=receipt["seq"])
        except Exception as exc:  # noqa: BLE001 — recorded, and retried before the next change
            if _superseded(exc, inverse, conn):
                continue                 # our own later change stands; nothing to withdraw
            _log.error("could not withdraw authority entry %s for a write that did not commit; "
                       "Origin holds reach this store does not (%s); held to retry",
                       receipt.get("seq"), entry.get("kind"), exc_info=True)
            with _owed_lock:
                _owed_withdrawals[int(receipt["seq"])] = inverse


_LATEST = re.compile(r"latest entry (\d+)")


def _subject_of(entry: dict) -> Optional[str]:
    if entry.get("kind") in ("edge.add", "edge.remove"):
        return f"edge:{entry['src']} {entry['dst']}"
    if entry.get("kind") == "grant":
        return f"grant:{entry['grant_id']}"
    return None


def _superseded(exc: BaseException, inverse: dict, conn) -> bool:
    """The authority answered 409 to a withdrawal: the row has changed since. Nothing is left to
    withdraw only if that later change is one this store committed, its receipt naming the entry
    the authority calls latest. Otherwise the authority may hold a change this store never wrote,
    and the withdrawal stays due."""
    for e in (exc, getattr(exc, "__cause__", None)):
        if getattr(e, "status", None) == 410:
            return True              # the operator resolved it at Origin
        if getattr(e, "status", None) == 409:
            m = _LATEST.search(str(getattr(e, "detail", "") or e))
            key = _subject_of(inverse)
            if not m or not key or conn is None:
                return False
            r = receipt_of_row(conn, key)
            return r is not None and int(r["seq"]) == int(m.group(1))
    return False


def confirm(done: List[tuple], conn=None) -> None:
    """Tell the authority these co-signed entries' writes committed, so none can be withdrawn
    later. One it does not hear is held as owed and told again by the next `retry_due`."""
    seqs = [int(r["seq"]) for _e, r, *_k in done
            if r and r.get("seq") is not None and r.get("outcome") != "unchanged"]
    tell = getattr(_authority, "confirm", None)
    if not seqs or tell is None:
        return
    try:
        tell(seqs)
    except Exception:  # noqa: BLE001 — recorded, and told again
        _log.warning("authority entries %s committed and not yet confirmed; held to retry",
                     seqs, exc_info=True)
        with _owed_lock:
            _owed.update(seqs)


def due(conn=None) -> List[tuple]:
    """Withdrawals the authority has not taken: `[(seq, inverse entry)]`, oldest first."""
    with _owed_lock:
        return sorted(_owed_withdrawals.items())


def retry_due(conn, now: Optional[float] = None, *, patient: bool = False) -> int:
    """Submit each owed withdrawal again and tell each owed confirmation again; returns how many
    withdrawals cleared. A withdrawal goes as the system principal (`retry` on the installed
    authority), still naming the entry it withdraws, so the authority takes it only while that
    entry is the latest change to its row. `patient` (the background reconcile) skips each one
    whose wait has not passed (`_retrying`); `now` is a `time.monotonic` reading."""
    if _authority is None:
        return 0
    retry = getattr(_authority, "retry", None)
    cleared = 0
    for seq, inverse in due():
        if patient and _retrying.waiting(seq, now) is not None:
            continue
        try:
            if retry is not None:
                retry(inverse, seq)
            else:
                _authority(inverse, proof=None, compensates=seq)
        except Exception as exc:  # noqa: BLE001 — still outstanding
            if not _superseded(exc, inverse, conn):
                why = f"{type(exc).__name__}: {exc}"
                if _retrying.failed(seq, why, now):
                    _log.warning("outstanding withdrawal of authority entry %s not taken yet: %s;"
                                 " retried with back-off, up to every %.0f s",
                                 seq, why, _retrying.most)
                continue
        _retrying.cleared(seq)
        with _owed_lock:
            _owed_withdrawals.pop(seq, None)
        cleared += 1
    tell = getattr(_authority, "confirm", None)
    with _owed_lock:
        owed = sorted(_owed)
    if owed and tell is not None:
        try:
            tell(owed)
        except Exception as exc:  # noqa: BLE001 — still owed
            _log.warning("authority entries %s still not confirmed: %s", owed, exc)
        else:
            with _owed_lock:
                _owed.difference_update(owed)
    return cleared


#: An unconfirmed entry younger than this is left to the write it was made for, which may still be
#: landing: `reconcile` judges only older ones, so it never withdraws a change in flight.
RECONCILE_GRACE_S = 120.0


def _subject_of_row(row_key: Optional[str]) -> Optional[str]:
    """This store's receipt subject for Origin's `row_key`, whose parts are newline-separated:
    `grant ID` is `grant:ID`, `edge SRC DST` is `edge:SRC DST`."""
    parts = (row_key or "").split("\n")
    if parts[0] in ("grant", "key") and len(parts) == 2:
        return f"{parts[0]}:{parts[1]}"
    if parts[0] == "edge" and len(parts) == 3:
        return f"edge:{parts[1]} {parts[2]}"
    return None


def _removes(entry: dict) -> bool:
    return entry.get("kind") == "edge.remove" or (entry.get("kind") == "grant"
                                                  and entry.get("state") == "deleted")


def _when(text: Optional[str]) -> Optional[datetime]:
    try:
        t = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def reconcile(conn, *, grace_s: float = RECONCILE_GRACE_S, now: Optional[datetime] = None,
              patient: bool = False) -> int:
    """Settle this service's unconfirmed entries at Origin against the rows here, then retry what
    is owed; returns how many withdrawals are still owed.

    Each entry older than `grace_s` is judged by this store's receipt for its row: one naming the
    entry, or a later entry of ours, means its write landed (or was overtaken by ours), and it is
    confirmed. A removal whose row is gone here landed too. A widening whose row here names no such
    receipt never landed, and is withdrawn. A narrowing that did not land leaves Origin narrower
    than this store, which refuses rather than grants; it is left for the operator. Each entry's
    body comes with Origin's list, so a pass reads no ledger page however many entries stay
    unsettled. With no authority installed, or one that cannot list its entries, only what is
    owed is retried."""
    ask = getattr(_authority, "unconfirmed", None)
    if ask is not None:
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(seconds=grace_s)
        landed = []
        for e in ask():
            seq, when = int(e["seq"]), _when(e.get("created_time"))
            subject = _subject_of_row(e.get("row_key"))
            if subject is None or when is None or when > cutoff:
                continue
            got = receipt_of_row(conn, subject)
            if got is not None and int(got["seq"]) >= seq:
                landed.append(seq)
                continue
            if not isinstance(e.get("body"), dict):
                continue                    # an Origin that lists no bodies settles nothing here
            body = {"kind": e.get("kind"), **e["body"]}
            if _removes(body):
                if got is None:
                    landed.append(seq)
                continue
            inverse = _inverse(body)
            if inverse is not None:
                with _owed_lock:
                    _owed_withdrawals.setdefault(seq, inverse)
        with _owed_lock:
            _owed.update(landed)
    retry_due(conn, patient=patient)
    return len(due())




# -- entries -------------------------------------------------------------------------------------

def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def target_digest(kind: Optional[str], value: Optional[str]) -> Optional[str]:
    """An invite target as the ledger carries it: a digest of the normalised value, never the
    value. Origin compares it with the claimant's own verified identity. `mantle.db` is
    embeddable and imports no sibling package, so this is its own copy of
    `prism.trust.ledger.target_digest`; Origin's cross-repo test holds the two to one answer."""
    import hashlib

    if not kind or not value:
        return None
    v = str(value).strip()
    if kind in ("email", "domain"):
        v = v.lower()
    return hashlib.sha256(f"agience-invite-target:{kind}:{v}".encode("utf-8")).hexdigest()


def grant_entry(grant: Any, *, state: Optional[str] = None) -> dict:
    """A grant (entity or stored document) as a `grant` entry. The actions are the CRUDEASIO
    flags set, effect-blind, as `Mask.to_flags` reads them. The effect is `allow` only for exactly
    that (`grant_is_allow`); anything else is `deny`, which is how every reach rule reads it.

    An invite also carries its target, as a kind and a digest, and its claim limit."""
    actions = [a for a in ACTIONS if _get(grant, "can_" + a, False)]
    effect = str(_get(grant, "effect") or "").strip().lower()
    gtype = str(_get(grant, "grantee_type") or "")
    invite = gtype == "invite"
    tkind = _get(grant, "target_entity_type") if invite else None
    digest = None
    if invite and tkind:
        # The stored document keeps the digest (`lattice_api.to_lattice_doc`); an entity has the
        # address itself.
        digest = _get(grant, "target_digest") or target_digest(tkind, _get(grant, "target_entity"))
    max_claims = _get(grant, "max_claims") if invite else None
    return {
        "kind": "grant",
        "grant_id": str(_get(grant, "id") or ""),
        "grantee_id": str(_get(grant, "grantee_id") or ""),
        "grantee_type": gtype,
        "resource_id": str(_get(grant, "resource_id") or ""),
        "actions": actions,
        "effect": "allow" if effect == "allow" else "deny",
        "state": state or str(_get(grant, "state") or "active"),
        "expires_at": _get(grant, "expires_at") or None,
        "target": {"kind": str(tkind), "digest": digest} if digest else None,
        "max_claims": int(max_claims) if invite and max_claims is not None else None,
    }


def _confers(entry: Optional[dict]) -> set:
    if not entry or entry.get("state") != "active" or entry.get("effect") != "allow":
        return set()
    return set(entry.get("actions") or ())


def _time(value: Any):
    """An expiry as an aware datetime; one that does not parse is the earliest time there is, so
    it never reads as a longer grant."""
    from datetime import datetime, timezone

    try:
        t = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return datetime.min.replace(tzinfo=timezone.utc)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def grant_widens(prior: Optional[dict], new: dict) -> bool:
    """Does `new` authorize anything `prior` did not, or for longer? Origin's own test
    (`authority_ledger._widens`), on the entries."""
    if prior and prior.get("effect") == "deny" and prior.get("state") == "active" and (
            new.get("effect") != "deny" or new.get("state") != "active"
            or not set(prior.get("actions") or ()) <= set(new.get("actions") or ())):
        return True
    if _confers(new) - _confers(prior):
        return True
    if prior and prior.get("effect") == "deny" and prior.get("state") == "active":
        a, b = prior.get("expires_at"), new.get("expires_at")
        if a != b and (a is None or (b is not None and _time(a) > _time(b))):
            return True                      # a deny that ends sooner lifts it sooner
    if _confers(new) and prior is not None:
        a, b = new.get("expires_at"), prior.get("expires_at")
        return a != b and (a is None or (b is not None and _time(a) > _time(b)))
    return False


def edge_widens(prior: Optional[tuple], origin: bool, propagate: Any) -> bool:
    """Does writing this `contains` edge widen reach over `prior` `(is_origin, propagate)`?"""
    if prior is None:
        return True
    if origin and not prior[0]:
        return True
    return not Mask.from_propagate(propagate).actions <= Mask.from_propagate(prior[1]).actions


def hold(cur, kind: str, subject: str, payload: dict, received_from: str) -> None:
    """Hold a widening that arrived from a peer (mesh consume) until a person here accepts it
    (`services.held_reach.accept`): it is not written, and the acceptance is the co-signed
    change. Only under threshold custody, where Origin decides reach by what it co-signed."""
    resource = payload.get("resource_id") if kind == "grant" else payload.get("src")
    cur.execute("INSERT INTO held_reach_change(kind, subject, payload, received_from, "
                "resource_id) VALUES(?,?,?,?,?)",
                (kind, subject, json.dumps(payload), received_from, resource))


def propagate_of(value: Any) -> Optional[list]:
    """An edge's stored `propagate` as the entry carries it: None when it conducts every action,
    else the actions it conducts, decoded exactly as the lattice reads the column."""
    if isinstance(value, str) and value.startswith("["):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    mask = Mask.from_propagate(value)
    if mask == TOP:
        return None
    return [a for a in ACTIONS if mask.allows(a)]


def edge_entry(src: str, dst: str, *, origin: bool, propagate: Any) -> dict:
    return {"kind": "edge.add", "src": str(src), "dst": str(dst), "origin": bool(origin),
            "propagate": propagate_of(propagate)}


def unedge_entry(src: str, dst: str) -> dict:
    return {"kind": "edge.remove", "src": str(src), "dst": str(dst)}


def root_entry(principal_id: str, root_id: Optional[str] = None) -> dict:
    return {"kind": "root", "principal_id": str(principal_id),
            "root_id": str(root_id or principal_id)}
