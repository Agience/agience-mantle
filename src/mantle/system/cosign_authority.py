"""Co-sign the authority Mantle already holds at Origin, once, on the operator's bootstrap
credential.

WHY. Origin decides key release by its own replica of the authority ledger, and its replica holds
only entries it co-signed. Changes made from now on are journaled as they happen
(`db.reach_journal`); what was granted before has never been seen by Origin. This pass submits the
current state of every containment edge, every key principal's origin root and every grant as
bootstrap entries, and keeps each receipt in the store's `authority_receipt` table. It runs before
`MANTLE_MASTER_KEY_CUSTODY=threshold` is turned on, and before `mantle.system.split_master_keys`,
whose check read needs Origin to know each key.

The credential is a dedicated bootstrap credential the operator obtains at Origin
(`POST /oracle/authority-ledger/bootstrap`): an hour at most, good for bootstrap entries and
nothing else, and withdrawn there with `DELETE`. The operator's ordinary access token is refused
for bootstrap entries.

Entries go to Origin in calls of up to `BOOTSTRAP_CHUNK` (500), and each call's receipts are kept
in one write. A malformed entry (400) is counted by reason and the run goes on; any other refusal
stops it, after the receipts before it are kept.

Order: edges, then roots (Origin checks a root against its own walk, which the edges decide), then
grants. Structure only goes to Origin: ids, actions, effect, state, expiry, an invite's target
digest and claim limit, masks.

A member with more than one creation edge (written by a move before the store kept one creation
edge per member) is submitted with the one `get_origin_parent` reads as its creation edge, and the
others as secondary containment, which conducts nothing upward. The pass reports how many.

Only what Origin has not co-signed goes: an edge or grant whose receipt the store already keeps
(written when the change was journaled, or by an earlier run) is left out (`pending`). Once
changes are journaled as they happen, Origin accepts a bootstrap only for ids it has not seen, and
only for ids the operator listed when opening the window, so a run is told which ids it may state
(`--ids-stdin`, one id per line): an entry stating any other id is left out, where an edge
states only its member, so a collection made before the ledger comes in under one made since. `--ids` prints the
ids the pending entries touch, for Origin to filter and list (`origin.scripts.authority_bootstrap
--unseen`, then `--ids-stdin`). With `--ids-stdin` the plan reads only what touches a listed id:
the containment edges with a listed end (by the edge indexes, in chunks of `IDS_CHUNK`), the roots
of listed principals and the grants naming a listed id. A pass then spends its bootstrap window
posting, not rescanning the store.

A row Origin refuses as malformed (400: a grant with no grantee, an id longer than Origin keeps)
reaches no one; it is counted by reason and the run goes on. A row Origin refuses because the
ledger already holds it (an ordinary entry made it, and this store kept no receipt) is counted as
held at Origin and the run goes on. Any other refusal stops the run.

Paced (`mantle.system.pace`): each call waits for the job's rate (`--rate`, or `MANTLE_JOB_RATE`,
entries a second), a 5xx or an unreachable Origin is tried again after a back-off, and a slow
Origin health check slows the run. So Origin's users keep their latency while it runs, and a 502
under load slows the seed without stopping it.

Idempotent: Origin answers an entry already in its replica `unchanged`, with that entry's receipt,
and appends nothing. Run it again after any interruption.

    python -m mantle.system.cosign_authority --dry-run
    python -m mantle.system.cosign_authority --count               # the store's counts, no plan
    python -m mantle.system.cosign_authority --ids                 # the pending entries' ids
    python -m mantle.system.cosign_authority --bootstrap-token-file /path/bootstrap.token [--ids-stdin]

The bootstrap credential is read from the file (or `MANTLE_BOOTSTRAP_CREDENTIAL_FILE`), used for
this run only, and never written anywhere. `--dry-run` counts what would be submitted and sends
nothing.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Iterator, Optional

logger = logging.getLogger("mantle.system.cosign_authority")

#: How often a long run says where it is.
PROGRESS_EVERY_S = 15.0
#: Listed ids per edge query when a run is told its ids (under SQLite's bound-variable limit).
IDS_CHUNK = 500


class Progress:
    """Entries submitted of the total, logged at most every `PROGRESS_EVERY_S` seconds, with the
    rate and the time left at that rate, so a slow run says where it is."""

    def __init__(self, total: int, clock=time.monotonic):
        self.total, self.n, self.clock = total, 0, clock
        self.start = self.last = clock()

    def step(self, group: str) -> None:
        now = self.clock()
        if self.n and now - self.last >= PROGRESS_EVERY_S:
            self.last = now
            rate = self.n / max(now - self.start, 1e-9)
            logger.info("co-sign: %d/%d (%d%%), at %s; %.1f/s, about %.0fs left", self.n,
                        self.total, 100 * self.n // max(self.total, 1), group, rate,
                        (self.total - self.n) / rate)
        self.n += 1

    def done(self) -> None:
        logger.info("co-sign: %d/%d in %.1fs", self.n, self.total, self.clock() - self.start)

_CONTAINS = "contains"


def _contains_edges(db) -> Iterator[dict]:
    """Every containment edge, straight from the table: a collection's member list is not read
    through `edges_of`, whose cap a large collection exceeds."""
    rows = db.graph.db.read().execute(
        "SELECT src, dst, propagate, is_origin, props FROM edge WHERE label = ? "
        "ORDER BY edge_key", (_CONTAINS,))
    for r in rows:
        yield _edge_row(r)


def _contains_edges_touching(db, ids: set) -> Iterator[dict]:
    """The containment edges with either end among ids, read through the src and dst indexes in
    chunks of `IDS_CHUNK`; each edge once."""
    seen = set()
    listed = sorted(ids)
    read = db.graph.db.read()
    for col in ("src", "dst"):
        for at in range(0, len(listed), IDS_CHUNK):
            chunk = listed[at:at + IDS_CHUNK]
            rows = read.execute(
                "SELECT edge_key, src, dst, propagate, is_origin, props FROM edge WHERE label = ? AND "
                f"{col} IN ({','.join('?' * len(chunk))})", (_CONTAINS, *chunk))
            for r in rows:
                if r["edge_key"] in seen:
                    continue
                seen.add(r["edge_key"])
                yield _edge_row(r)


def _edge_row(r) -> dict:
    props = {}
    try:
        props = json.loads(r["props"]) if r["props"] else {}
    except ValueError:
        pass
    prop = r["propagate"] if r["propagate"] is not None else props.get("propagate")
    is_origin = r["is_origin"] if r["is_origin"] is not None else props.get("is_origin")
    return {"src": r["src"], "dst": r["dst"], "propagate": prop, "is_origin": bool(is_origin)}


def _key_principals(db) -> list:
    from mantle.search.mantle.oracle import SHARE_CONTENT_TYPE, LatticeMasterKeyStore

    out = set()
    for ct in (LatticeMasterKeyStore.CONTENT_TYPE, SHARE_CONTENT_TYPE):
        for doc in db.artifacts.list_artifacts(content_type=ct):
            rid = str(doc.get("id") or "")
            if rid.startswith("master-key:"):
                out.add(rid[len("master-key:"):])
    return sorted(out)


def _grant_docs(db) -> list:
    from mantle.db.reach_journal import GRANT_CT
    return list(db.artifacts.list_artifacts(content_type=GRANT_CT, include_archived=True))


def plan(db, only: Optional[set] = None) -> dict:
    """What a run would submit, as entries, in order, and how many members had more than one
    creation edge; with `only`, just the entries touching a listed id (each may name others too,
    which `cosign` leaves out), read without a scan of the whole store."""
    from mantle.db import reach_journal as j
    from mantle.db.lattice_api import get_origin_parent, get_origin_root

    started = time.monotonic()
    edges, extra = [], 0
    parents: dict = {}
    for e in (_contains_edges(db) if only is None else _contains_edges_touching(db, only)):
        origin = e["is_origin"]
        if origin:
            if e["dst"] not in parents:
                p = get_origin_parent(db, e["dst"])
                parents[e["dst"]] = p[0] if p else None
            if parents[e["dst"]] != e["src"]:
                origin, extra = False, extra + 1
        edges.append(j.edge_entry(e["src"], e["dst"], origin=origin, propagate=e["propagate"]))
    edges.sort(key=lambda x: (not x["origin"], x["src"], x["dst"]))
    roots = [j.root_entry(p, str(get_origin_root(db, p))) for p in _key_principals(db)
             if only is None or p in only]
    grants = [g for g in (j.grant_entry(d) for d in _grant_docs(db))
              if only is None or set(entry_ids(g)) & only]
    logger.info("plan: %d edge(s), %d root(s), %d grant(s) (%.1fs)", len(edges), len(roots),
                len(grants), time.monotonic() - started)
    return {"edges": edges, "roots": roots, "grants": grants, "secondary": extra}


def _count_type(db, content_type: str) -> int:
    """Rows of one content type: the store's counter where it keeps one (the lattice), else a count
    of the listing."""
    counter = getattr(db.artifacts, "count_by_content_type", None)
    if counter is not None:
        return int(counter(content_type))
    return sum(1 for _ in db.artifacts.list_artifacts(content_type=content_type))


def store_counts(db) -> Optional[dict]:
    """What the store holds of each kind a plan reads: containment edges, key documents and grants,
    from the store's counters (the edge label extent, the content-type counts). No row is read and
    no parent or root is walked, so it answers in seconds on any store; None when the store's edge
    labels are not measured yet, since an absent counter is no count. These are not the plan's counts (a key
    document of another form, an archived grant): a caller compares two readings of this, to see
    what the store gained between them."""
    from mantle.db.reach_journal import GRANT_CT
    from mantle.search.mantle.oracle import SHARE_CONTENT_TYPE, LatticeMasterKeyStore

    edges = db.graph.count_edges_by_label(_CONTAINS)
    if edges is None:
        return None
    roots = sum(_count_type(db, ct) for ct in (LatticeMasterKeyStore.CONTENT_TYPE, SHARE_CONTENT_TYPE))
    return {"edges": int(edges), "roots": roots, "grants": _count_type(db, GRANT_CT)}


def entry_ids(entry: dict) -> list:
    """The ids an entry states, as Origin reads them (`authority_ledger._entry_ids`)."""
    if entry["kind"] == "grant":
        return [entry["grant_id"], entry["resource_id"]]
    if entry["kind"] in ("edge.add", "edge.remove"):
        return [entry["src"], entry["dst"]]
    return [entry["principal_id"]]


def stated_ids(entry: dict) -> list:
    """The ids a bootstrap entry must find unseen at Origin (`authority_ledger._bootstrap_allowed`):
    an edge states only its member, since a collection made before the ledger may sit under one
    made since; every other entry states each id it names. The listed ids are the unseen ones, so
    an edge whose member is listed goes, and Origin refuses it when the member is seen after all."""
    if entry["kind"] == "edge.add":
        return [entry["dst"]]
    return entry_ids(entry)


def pending(db, p: Optional[dict] = None) -> dict:
    """The plan without the edges and grants whose receipt the store keeps: Origin co-signed
    those already. A key root keeps no receipt, so every root stays; Origin's filter of the ids
    it has seen decides those."""
    p = p or plan(db)
    # One read of every receipt subject and one pass over the plan: linear in the store's size.
    kept = {r[0] for r in db.graph.db.read().execute("SELECT subject FROM authority_receipt")}
    from mantle.services.authority_ledger import core_only_of, reach_ids

    # Reach on a node only the core holds is the core's alone: nothing to co-sign. One chunked
    # read for the whole plan, not one per entry.
    only = core_only_of([e for g in ("edges", "grants") for e in p[g]], db)
    out, held = {"roots": list(p["roots"])}, 0
    for g in ("edges", "grants"):
        out[g] = [e for e in p[g]
                  if _key(e) not in kept and not any(i in only for i in reach_ids(e))]
        held += len(p[g]) - len(out[g])
    out["secondary"] = p["secondary"]
    out["held"] = held
    return out


def pending_ids(db) -> list:
    p = pending(db)
    return sorted({i for g in ("edges", "roots", "grants") for e in p[g] for i in entry_ids(e)})


def _key(entry: dict) -> str:
    if entry["kind"] == "grant":
        return f"grant:{entry['grant_id']}"
    if entry["kind"] == "root":
        return f"root:{entry['principal_id']}"
    return f"edge:{entry['src']} {entry['dst']}"


#: Origin's words for a bootstrap row it already holds from an ordinary entry
#: (`authority_ledger._bootstrap_allowed`): a grant, an edge or an id the ledger already holds.
_HELD_AT_ORIGIN = "the ledger already holds"


def _already_held(answer: dict) -> bool:
    return answer.get("status") == 403 and _HELD_AT_ORIGIN in str(answer.get("detail") or "")


def cosign(db, custodian, bootstrap_credential: str, only: Optional[set] = None,
           pace=None) -> dict:
    """Submit the pending entries as bootstrap entries and keep the receipts; with `only`, just
    the entries whose stated ids are all in it (`stated_ids`). Returns the counts. Each call goes at `pace`
    (`mantle.system.pace.Pace`; unpaced when None), which tries a 5xx again after a back-off.
    Stops at the first refusal, naming it: a partial replica is safe to extend by running again."""
    from mantle.clients.origin_key_share_client import (BOOTSTRAP_CHUNK, AuthorityRefused,
                                                        CustodianUnavailable)
    from mantle.services.authority_ledger import receipt_of
    from mantle.system.pace import Pace

    pace = pace or Pace(name="co-sign")

    started = time.monotonic()
    p = pending(db, plan(db, only))
    logger.info("pending: %d edge(s), %d root(s), %d grant(s) not yet co-signed; %d co-signed "
                "before (%.1fs)", len(p["edges"]), len(p["roots"]), len(p["grants"]), p["held"],
                time.monotonic() - started)
    counts = {"edges": 0, "roots": 0, "grants": 0, "appended": 0, "unchanged": 0,
              "secondary": p["secondary"], "held": p["held"], "left_out": 0, "malformed": 0,
              "left_out_by_kind": {"edges": 0, "roots": 0, "grants": 0}, "left_out_grantees": {},
              "malformed_by_reason": {}, "malformed_by_kind": {"edges": 0, "roots": 0, "grants": 0},
              "held_at_origin": 0, "held_at_origin_by_kind": {"edges": 0, "roots": 0, "grants": 0}}
    todo = []
    for group in ("edges", "roots", "grants"):
        for entry in p[group]:
            if only is not None and not set(stated_ids(entry)) <= only:
                counts["left_out"] += 1
                counts["left_out_by_kind"][group] += 1
                if group == "grants":
                    who = str(entry.get("grantee_id") or "")
                    counts["left_out_grantees"][who] = counts["left_out_grantees"].get(who, 0) + 1
                continue
            todo.append((group, entry))
    progress = Progress(len(todo))
    logger.info("co-signing %d entr%s; %d left out as touching ids Origin has seen", len(todo),
                "y" if len(todo) == 1 else "ies", counts["left_out"])
    queue = todo
    while queue:
        chunk, queue = queue[:BOOTSTRAP_CHUNK], queue[BOOTSTRAP_CHUNK:]
        pace.tick(len(chunk))
        answers = pace.call(custodian.submit_bootstrap_entries, [e for _, e in chunk],
                            credential=bootstrap_credential)
        rows, stop = [], None
        for (group, entry), answer in zip(chunk, answers):
            progress.step(group)
            if answer.get("outcome") == "refused":
                # A malformed row (a grant with no grantee, an id past Origin's length) is refused
                # as a 400 and reaches no one: it is counted by reason and the run goes on. So is
                # a row Origin already holds from an ordinary entry, whose receipt this store does
                # not keep: Origin has it, so nothing is missing. Any other refusal is Origin's
                # authority speaking, and stops the run.
                if _already_held(answer):
                    counts["held_at_origin"] += 1
                    counts["held_at_origin_by_kind"][group] += 1
                    continue
                if answer.get("status") != 400:
                    stop = AuthorityRefused(int(answer.get("status") or 403),
                                            answer.get("detail") or "refused")
                    break
                counts["malformed"] += 1
                reason = str(answer.get("detail"))[:120]
                counts["malformed_by_reason"][reason] = counts["malformed_by_reason"].get(reason, 0) + 1
                counts["malformed_by_kind"][group] += 1
                continue
            outcome = answer.get("outcome") or "appended"
            counts[outcome] = counts.get(outcome, 0) + 1
            counts[group] += 1
            receipt = receipt_of(answer)
            if receipt:
                rows.append((_key(entry), entry["kind"], receipt["seq"], receipt["entry_hash"],
                             receipt["signature"], receipt["kid"]))
        if rows:
            with db.graph.db.write() as cur:
                cur.executemany(
                    "INSERT OR REPLACE INTO authority_receipt(subject, kind, seq, entry_hash,"
                    " signature, kid) VALUES(?,?,?,?,?,?)", rows)
        if stop is not None:
            raise stop
        if len(answers) < len(chunk):
            if not (answers and _already_held(answers[-1])):
                raise CustodianUnavailable(f"Origin answered {len(answers)} of {len(chunk)} entries")
            # Origin ends a call at a refusal that is not a malformed row: the rows after a held
            # one go again.
            queue = chunk[len(answers):] + queue
    progress.done()
    counts["retries"] = pace.retries
    return counts


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")             # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ids", action="store_true", help="print the ids the pending entries touch")
    ap.add_argument("--count", action="store_true",
                    help="print the store's counts of edges, key documents and grants, with no plan")
    ap.add_argument("--ids-stdin", action="store_true",
                    help="state only entries whose ids are all among those on stdin, one per line")
    ap.add_argument("--rate", type=float, default=None,
                    help="entries a second sent to Origin (default MANTLE_JOB_RATE; 0 is unpaced)")
    ap.add_argument("--bootstrap-token-file",
                    default=os.getenv("MANTLE_BOOTSTRAP_CREDENTIAL_FILE", ""),
                    help="the bootstrap credential the operator obtained at Origin")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    credential = ""
    if not args.dry_run and not args.ids and not args.count:
        if not args.bootstrap_token_file:
            ap.error("the bootstrap credential is required: --bootstrap-token-file or "
                     "MANTLE_BOOTSTRAP_CREDENTIAL_FILE (POST /oracle/authority-ledger/bootstrap "
                     "at Origin)")
        with open(args.bootstrap_token_file, encoding="utf-8") as fh:
            credential = fh.read().strip()
        if not credential:
            ap.error(f"{args.bootstrap_token_file} is empty")

    from prism.trust.key_manager import init_encryption_key, init_nonce_secret
    init_encryption_key()
    init_nonce_secret()
    from mantle.services import peer_signing
    peer_signing.init()
    from mantle.services.dependencies import get_store_db

    db = next(get_store_db())
    if args.count:
        c = store_counts(db)
        if c is None:
            print("mantle counts: not measured (the edge label counters are not built)")
            return 3
        print(f"mantle counts: edges={c['edges']} roots={c['roots']} grants={c['grants']}")
        return 0
    if args.ids:
        for i in pending_ids(db):
            print(i)
        return 0
    if args.dry_run:
        p = plan(db)
        left = pending(db, p)
        print(f"would co-sign {len(p['edges'])} containment edge(s), {len(p['roots'])} key "
              f"root(s) and {len(p['grants'])} grant(s) at Origin; {p['secondary']} extra "
              f"creation edge(s) go as secondary containment; {left['held']} already co-signed")
        return 0
    only = {ln.strip() for ln in sys.stdin if ln.strip()} if args.ids_stdin else None

    from mantle.clients.origin_key_share_client import OriginShareCustodian

    from mantle.system.pace import Pace

    custodian = OriginShareCustodian()
    try:
        counts = cosign(db, custodian, credential, only, Pace.from_env("co-sign", args.rate))
    except Exception as exc:  # noqa: BLE001 — reported by name; a rerun resumes
        logger.error("co-signing stopped: %s. Nothing already co-signed is lost; run again "
                     "with a new bootstrap credential.", exc)
        return 1
    finally:
        # The credential is good for this batch only, finished or not.
        try:
            custodian.bootstrap_done(credential)
        except Exception:  # noqa: BLE001 — it still lapses at its expiry
            logger.warning("Origin was not told the bootstrap batch is over; the credential "
                           "lapses at its expiry", exc_info=True)
    print(f"co-signed {counts['edges']} edge(s), {counts['roots']} root(s), {counts['grants']} "
          f"grant(s): {counts['appended']} appended, {counts['unchanged']} already held; "
          f"{counts['secondary']} extra creation edge(s) as secondary containment; "
          f"{counts['held']} co-signed before; "
          f"left out, touching ids Origin has seen: {counts['left_out_by_kind']['edges']} edge(s), "
          f"{counts['left_out_by_kind']['roots']} root(s), {counts['left_out_by_kind']['grants']} grant(s); "
          f"malformed, refused: {counts['malformed_by_kind']['edges']} edge(s), "
          f"{counts['malformed_by_kind']['roots']} root(s), {counts['malformed_by_kind']['grants']} grant(s); "
          f"held at Origin already, by an ordinary entry: {counts['held_at_origin_by_kind']['edges']} edge(s), "
          f"{counts['held_at_origin_by_kind']['roots']} root(s), {counts['held_at_origin_by_kind']['grants']} grant(s)")
    for who, n in sorted(counts["left_out_grantees"].items()):
        print(f"left out: {n} grant(s) to {who}")
    for reason, n in sorted(counts["malformed_by_reason"].items()):
        print(f"malformed: {n} x {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
