"""Drop each owner grant a person's grants on containers already cover (Pharos
design/ownership-from-containment.md, Migration step 2).

A person holds a grant on every artifact they made in the current store, each issued at its
creation. What they reach comes from the grants on the containers above those artifacts, carried
down containment edges (architecture §51), so the per-artifact grants add nothing but rows to read.
This pass revokes, for one person at a time, each active allow of theirs that:

  * they issued to themselves (`granted_by` is the person): a grant someone else gave them is a
    share, and is kept;
  * sits on a node they already reach, for every action the grant carries, from the grants they
    keep: share and admin up its creation chain (`lightcone.held_up_chain`), every other action
    through the light cone (`diamond.Visible`), with the grants on that node itself left out.

Every deny is kept. Grants are decided parents first (the shallower node on its creation chain
first), each against the grants still kept, so two grants that cover each other are never both
dropped. A dropped grant was reached from the kept ones, so what it reached still is: the pass
changes no one's reach. It writes grants only, never an artifact, an edge or a key.

Each revocation is written as the app writes one (`update_grant`), journaled to Origin to be
co-signed as a narrowing by the system principal (`authority_ledger.install_for_cli`). The writes
go in batches; a stopped run is resumed by running it again, which reads the grants as they now
stand and finds the revoked ones gone. `--dry-run` decides and counts and writes nothing.

The report is the check. For the person and for each person they shared with, it compares what
they reach before and after, action by action: the light cone of every action but share and admin,
and share and admin held on every node of their read cone and every node a dropped grant sat on.
`reach_ok` is true when nothing changed; on a dry run, "after" is what the kept grants give.

    python -m mantle.system.collapse_grants --as PERSON [--dry-run]
    python -m mantle.system.collapse_grants --all [--dry-run]

prints one JSON report per person and exits 1 when any report's reach check fails.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from mantle.attenuation import ACTIONS, CREATION_ONLY

logger = logging.getLogger("collapse_grants")

#: Revocations written per batch.
BATCH = 500
#: Grants decided between two progress lines.
PROGRESS = 5000


@dataclass
class Report:
    person: str
    grants_read: int = 0
    denies: int = 0
    shares: int = 0
    candidates: int = 0
    dropped: int = 0
    written: int = 0
    kept: int = 0
    reach_checked: Dict[str, int] = field(default_factory=dict)
    reach_changed: List[str] = field(default_factory=list)
    grantees: int = 0
    grantees_changed: List[str] = field(default_factory=list)
    dry_run: bool = False
    seconds: float = 0.0

    @property
    def reach_ok(self) -> bool:
        return not self.reach_changed and not self.grantees_changed

    def as_dict(self) -> Dict[str, Any]:
        return {"person": self.person, "grants_read": self.grants_read, "denies": self.denies,
                "shares": self.shares, "candidates": self.candidates, "dropped": self.dropped,
                "written": self.written, "kept": self.kept, "reach_checked": self.reach_checked,
                "reach_changed": self.reach_changed, "grantees": self.grantees,
                "grantees_changed": self.grantees_changed, "reach_ok": self.reach_ok,
                "dry_run": self.dry_run, "seconds": round(self.seconds, 1)}


# -- reads ------------------------------------------------------------------------------------

def _held(db, person: str) -> list:
    """The person's own active, unexpired grants (`ReachGrant`), a group's left out."""
    from mantle.db.lattice_api import active_reach_grants
    return [g for g in active_reach_grants(db, person, "user")
            if g.grantee_type == "user" and g.resource_id]


def _docs_field(db, ids: Iterable[str], name: str) -> Dict[str, str]:
    """Each grant id's `name` field, read in SQL 400 ids a statement."""
    wanted = sorted({str(i) for i in ids if i})
    out: Dict[str, str] = {}
    conn = db.artifacts.db.read()
    for at in range(0, len(wanted), 400):
        part = wanted[at:at + 400]
        for gid, value in conn.execute(
                "SELECT id, json_extract(doc, '$.%s') FROM vertex WHERE id IN (%s) AND json_valid(doc)"
                % (name, ",".join("?" * len(part))), part):
            out[str(gid)] = str(value or "")
    return out


def _shared_to(db, person: str) -> List[str]:
    """The people `person` gave a grant to: the grantees of the active user grants they issued."""
    from mantle.db.reach_journal import GRANT_CT
    conn = db.artifacts.db.read()
    rows = conn.execute(
        "SELECT DISTINCT json_extract(doc, '$.grantee_id') FROM vertex WHERE ct = ? AND json_valid(doc)"
        " AND json_extract(doc, '$.granted_by') = ? AND json_extract(doc, '$.grantee_type') = 'user'"
        " AND COALESCE(json_extract(doc, '$.state'), 'active') = 'active'", (GRANT_CT, person))
    return sorted({str(r[0]) for r in rows if r[0] and str(r[0]) != person})


def people(db) -> List[str]:
    """Every person holding an active grant of their own."""
    from mantle.db.reach_journal import GRANT_CT
    conn = db.artifacts.db.read()
    rows = conn.execute(
        "SELECT DISTINCT json_extract(doc, '$.grantee_id') FROM vertex WHERE ct = ? AND json_valid(doc)"
        " AND json_extract(doc, '$.grantee_type') = 'user'"
        " AND COALESCE(json_extract(doc, '$.state'), 'active') = 'active'", (GRANT_CT,))
    return sorted({str(r[0]) for r in rows if r[0]})


def _depths(db, nodes: Iterable[str]) -> Dict[str, int]:
    """Each node's depth on its creation chain (a root is 0), each parent read once."""
    from mantle.db.lattice_api import get_origin_parent
    parent: Dict[str, Optional[str]] = {}
    out: Dict[str, int] = {}

    def up(n: str) -> Optional[str]:
        if n not in parent:
            p = get_origin_parent(db, n)
            parent[n] = str(p[0]) if p and p[0] else None
        return parent[n]

    for start in nodes:
        path, cur = [], str(start)
        while cur not in out and cur not in path and len(path) <= 10_000:
            path.append(cur)
            nxt = up(cur)
            if nxt is None:
                break
            cur = nxt
        base = out.get(cur, -1) if cur in out else -1
        for n in reversed(path):
            base += 1
            out[n] = base
    return out


# -- the seeds ---------------------------------------------------------------------------------

class _Seeds:
    """The person's allow and deny seeds for each action, with the allows counted per node so a
    revoked grant leaves a node a seed only while another kept grant there carries the action."""

    def __init__(self, grants: list) -> None:
        self.allow: Dict[str, Dict[str, int]] = {a: {} for a in ACTIONS}
        #: The nodes each action's kept allows sit on: kept in step with `allow`, so a decision
        #: reads it as it stands rather than copying the person's whole seed set (B-8098).
        self.live: Dict[str, Set[str]] = {a: set() for a in ACTIONS}
        self.deny: Dict[str, Set[str]] = {a: set() for a in ACTIONS}
        for g in grants:
            self.add(g)

    @staticmethod
    def actions_of(g) -> Tuple[str, ...]:
        return tuple(a for a in ACTIONS if g.mask.carries(a))

    def add(self, g) -> None:
        for a in self.actions_of(g):
            if g.mask.allows(a):
                self.allow[a][g.resource_id] = self.allow[a].get(g.resource_id, 0) + 1
                self.live[a].add(g.resource_id)
            else:
                self.deny[a].add(g.resource_id)

    def drop(self, g) -> None:
        for a in self.actions_of(g):
            if g.mask.allows(a):
                left = self.allow[a].get(g.resource_id, 0) - 1
                if left > 0:
                    self.allow[a][g.resource_id] = left
                else:
                    self.allow[a].pop(g.resource_id, None)
                    self.live[a].discard(g.resource_id)

    def allows(self, action: str) -> Set[str]:
        """The nodes the kept allows for `action` sit on: the live set, read and never changed
        by the caller."""
        return self.live[action]


class _Without(AbstractSet):
    """A set read as if one member were not in it, with no copy: the seeds above a node are the
    person's seeds less the node itself, asked of once per grant. It is read-only, so a `Reach`
    made on it reads it in place (B-8098)."""

    __slots__ = ("_base", "_gone")

    def __init__(self, base: Set[str], gone: str) -> None:
        self._base, self._gone = base, gone

    def __contains__(self, x) -> bool:
        return x != self._gone and x in self._base

    def __iter__(self):
        return (x for x in self._base if x != self._gone)

    def __len__(self) -> int:
        return len(self._base) - (self._gone in self._base)

    def __bool__(self) -> bool:
        return len(self) > 0


def _denied(db, deny: Set[str], action: str) -> Optional[FrozenSet[str]]:
    """Everything a deny seed reaches for `action` (diamond's `Reach`, the deny side `Visible`
    subtracts), or None when it is too wide to read. The pass keeps every deny, so this is read
    once per action, not once per grant."""
    from mantle.db.edge import EdgesTruncated
    from mantle.search.mantle.diamond import Reach
    if not deny:
        return frozenset()
    try:
        return Reach(db, deny, action, deny=True).closure()
    except EdgesTruncated:
        return None


def _covered(db, node: str, action: str, allow: Set[str], deny: Set[str],
             denied: Optional[FrozenSet[str]] = None) -> bool:
    """Do the seeds reach `node` for `action` from above, the grants on `node` itself left out?
    A deny on the node holds whatever its grants say, so the action is covered there too.

    `denied` is what the deny seeds reach (`_denied`). A node no deny reaches is covered when an
    allow above it holds it up its creation chain, the first answer tried; only a node the chain
    does not settle is asked of `Visible`."""
    from mantle.search.mantle.diamond import Visible
    from mantle.search.mantle.lightcone import held_up_chain
    if node in deny:
        return True
    above = _Without(allow, node)
    if not above:
        return False
    if action in CREATION_ONLY:
        return held_up_chain(db, node, action, above, deny)
    clear = not deny or (denied is not None and node not in denied)
    if clear and held_up_chain(db, node, action, above, deny):
        return True                         # up the creation chain, with no deny reaching it
    if denied is not None and node in denied:
        return False                        # a deny reaches it: Visible would take it away
    return node in Visible(db, above, deny, action).of({node})


# -- the check -----------------------------------------------------------------------------------

def _reach(db, seeds: _Seeds, nodes: Iterable[str]) -> Dict[str, FrozenSet[str]]:
    """What the seeds reach, per action: the cone of every action but share and admin, and for
    share and admin the members of `nodes` held up their creation chain."""
    from mantle.search.mantle.diamond import cone
    from mantle.search.mantle.lightcone import held_up_chain
    out: Dict[str, FrozenSet[str]] = {}
    nodes = sorted(set(nodes))
    for a in ACTIONS:
        allow, deny = seeds.allows(a), seeds.deny[a]
        if a in CREATION_ONLY:
            out[a] = frozenset(n for n in nodes
                               if n not in deny and held_up_chain(db, n, a, allow, deny))
        else:
            out[a] = cone(db, allow, deny, a)[0]
    return out


def _changed(before: Dict[str, FrozenSet[str]], after: Dict[str, FrozenSet[str]]) -> List[str]:
    return [a for a in ACTIONS if before.get(a, frozenset()) != after.get(a, frozenset())]


# -- the pass ------------------------------------------------------------------------------------

def collapse(db, person: str, *, dry_run: bool = False, batch: int = BATCH) -> Report:
    """Revoke `person`'s owner grants their kept grants already cover; see the module doc."""
    t0 = time.perf_counter()
    rep = Report(person=person, dry_run=dry_run)
    held = _held(db, person)
    rep.grants_read = len(held)
    issuer = _docs_field(db, [g.id for g in held], "granted_by")
    seeds = _Seeds(held)
    rep.denies = sum(1 for g in held if not g.mask.is_allow)
    allows = [g for g in held if g.mask.is_allow]
    own = [g for g in allows if issuer.get(g.id) == person]
    rep.shares = len(allows) - len(own)
    rep.candidates = len(own)

    depth = _depths(db, {g.resource_id for g in own})
    denied = {a: _denied(db, seeds.deny[a], a) for a in ACTIONS if a not in CREATION_ONLY}
    logger.info("%s: %d grants, %d to decide (depths read in %.1f s)", person, len(held), len(own),
                time.perf_counter() - t0)
    dropped = []
    order = sorted(own, key=lambda g: (depth.get(g.resource_id, 0), g.resource_id, g.id))
    for i, g in enumerate(order, 1):
        acts = [a for a in seeds.actions_of(g) if g.mask.allows(a)]
        if acts and all(_covered(db, g.resource_id, a, seeds.allows(a), seeds.deny[a],
                                 denied.get(a)) for a in acts):
            seeds.drop(g)
            dropped.append(g)
        if i % PROGRESS == 0:
            logger.info("%s: %d of %d decided, %d dropped, %.0f s", person, i, len(order),
                        len(dropped), time.perf_counter() - t0)
    rep.dropped = len(dropped)
    rep.kept = rep.grants_read - rep.dropped

    whole = _Seeds(held)
    probe = {g.resource_id for g in held}
    before = _reach(db, whole, probe)
    probe |= set(before["read"])
    before = _reach(db, whole, probe)
    grantees = _shared_to(db, person)
    rep.grantees = len(grantees)
    theirs = {who: _reach(db, _Seeds(_held(db, who)), probe) for who in grantees}

    if not dry_run:
        rep.written = _revoke(db, [g.id for g in dropped], batch)
        after = _reach(db, _Seeds(_held(db, person)), probe)
        rep.grantees_changed = [who for who in grantees
                                if _changed(theirs[who], _reach(db, _Seeds(_held(db, who)), probe))]
    else:
        after = _reach(db, seeds, probe)
    rep.reach_checked = {a: len(before[a]) for a in ACTIONS}
    rep.reach_changed = _changed(before, after)
    rep.seconds = time.perf_counter() - t0
    return rep


def _revoke(db, grant_ids: List[str], batch: int) -> int:
    """Revoke these grants as the app revokes one, `batch` at a time, under the platform system
    principal (`system_acting_context`), whose narrowings Origin co-signs; returns how many were
    written. A grant no longer active is passed over, so a rerun writes only what is left."""
    from mantle.db.lattice_api import from_lattice_doc, update_grant
    from mantle.entities.grant import Grant
    from mantle.services import grant_key_service
    from mantle.services.system_identity import system_acting_context

    written = 0
    with system_acting_context(db=db) as acting:
        for at in range(0, len(grant_ids), batch):
            for gid in grant_ids[at:at + batch]:
                g = from_lattice_doc(db.artifacts.get_artifact(gid), Grant, strict=False)
                if g is None or g.state != Grant.STATE_ACTIVE:
                    continue
                now = datetime.now(timezone.utc).isoformat()
                g.state, g.revoked_by, g.revoked_at, g.modified_time = (
                    Grant.STATE_REVOKED, acting.principal_id, now, now)
                update_grant(db, g)
                written += 1
                try:
                    grant_key_service.invalidate_for(db, g)
                except Exception:  # noqa: BLE001 — a stale memo is bounded by its time to live
                    logger.warning("grant-cache invalidation failed for grant %s", gid,
                                   exc_info=True)
            logger.info("revoked %d of %d", min(at + batch, len(grant_ids)), len(grant_ids))
    return written


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")             # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(prog="python -m mantle.system.collapse_grants",
                                 description="Drop the owner grants containment already gives.")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--as", dest="person", help="the person's user id")
    who.add_argument("--all", action="store_true", help="every person holding a grant")
    ap.add_argument("--dry-run", action="store_true", help="decide and count; write nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    from mantle.services.dependencies import get_store_db
    db = next(get_store_db())
    if not args.dry_run:
        from mantle.services.authority_ledger import install_for_cli
        install_for_cli()             # each revocation is journaled to Origin, as the app's is
    ok = True
    for person in (people(db) if args.all else [args.person]):
        rep = collapse(db, person, dry_run=args.dry_run)
        print(json.dumps(rep.as_dict()))
        ok = ok and rep.reach_ok
    return 0 if ok else 1


__all__ = ["BATCH", "Report", "collapse", "main", "people"]


if __name__ == "__main__":
    sys.exit(main())
