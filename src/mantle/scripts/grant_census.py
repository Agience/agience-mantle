#!/usr/bin/env python3
"""Count a node's grants by what they are and where they sit, read-only.

    python -m mantle.scripts.grant_census --path /srv/lattice.db
    python -m mantle.scripts.grant_census --path /srv/lattice.db --json

It opens the lattice file read-only (`mode=ro`), so it runs on a restored copy or beside a running
node without writing a byte. It answers, in counts:

- grants in all, by grantee type, by state and by effect;
- the grantees holding the most grants;
- duplicates: more than one live grant naming the same resource and grantee;
- orphans: grants whose resource is no longer in the store;
- what the grants are on: containers (an artifact with members) or members;
- redundant member grants: a user's grant on a member whose origin container already gives that
  user an admin grant, so the walk reaches the member without it;
- the origin containers whose members carry the most grants, with how many members each has.

Ids are shown as their first eight characters: enough to tell rows apart in a report, and no name
or content is read.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter
from typing import Any, Dict

from mantle.config import DEFAULT_LATTICE_PATH

GRANT_CT = "application/vnd.agience.grant+json"
_ENV = "MANTLE_LATTICE_PATH"
TOP = 15

#: Every grant row, with the fields the census reads. A grant is written in place under its own
#: id, so a row is a grant. The counting is done here, in Python, never by the lattice.
_GRANTS = (
    "SELECT json_extract(doc, '$.grantee_type'), json_extract(doc, '$.grantee_id'),"
    " json_extract(doc, '$.resource_id'), json_extract(doc, '$.state'),"
    " json_extract(doc, '$.effect'), json_extract(doc, '$.can_admin')"
    " FROM vertex WHERE ct = ?")


def _short(v: Any) -> str:
    return str(v or "")[:8]


def census(conn: sqlite3.Connection, top: int = TOP) -> Dict[str, Any]:
    """The census of the grants in an open lattice, as a dict of counts."""
    cur = conn.cursor()
    rows = [(t, g, r, s or "active", e or "allow", bool(a))
            for t, g, r, s, e, a in cur.execute(_GRANTS, (GRANT_CT,))]
    live = [row for row in rows if row[3] == "active"]

    def first(sql: str, *args) -> Any:
        hit = cur.execute(sql, args).fetchone()
        return hit[0] if hit else None

    places: Dict[str, tuple] = {}

    def place(resource: str) -> tuple:
        """(present, is a container, origin container) for one resource, read once."""
        if resource not in places:
            present = bool(first("SELECT 1 FROM vertex WHERE root_id = ? LIMIT 1", resource)
                           or first("SELECT 1 FROM vertex WHERE id = ? LIMIT 1", resource))
            container = bool(first(
                "SELECT 1 FROM edge WHERE src = ? AND label = 'contains' LIMIT 1", resource))
            origin = first("SELECT src FROM edge WHERE dst = ? AND label = 'contains'"
                           " AND is_origin = 1 LIMIT 1", resource)
            places[resource] = (present, container, origin)
        return places[resource]

    admins = {(r, g) for t, g, r, _s, e, a in live if t == "user" and e == "allow" and a}
    pairs = Counter((r, t, g) for t, g, r, *_ in live)
    orphans = on_containers = on_members = redundant = 0
    by_origin: Counter = Counter()
    for t, g, r, *_ in live:
        present, container, origin = place(r)
        if not present:
            orphans += 1
            continue
        if container:
            on_containers += 1
            continue
        on_members += 1
        if origin:
            by_origin[origin] += 1
            if t == "user" and (origin, g) in admins:
                redundant += 1

    def members(src: str) -> int:
        return sum(1 for _ in cur.execute(
            "SELECT 1 FROM edge WHERE src = ? AND label = 'contains'", (src,)))

    roots = {r for (r,) in cur.execute(
        "SELECT COALESCE(root_id, id) FROM vertex WHERE ct IS NOT ?", (GRANT_CT,))}
    return {
        "grants": len(rows),
        "active": len(live),
        "artifacts": len(roots),
        "by_grantee_type": dict(Counter(row[0] for row in rows).most_common()),
        "by_state": dict(Counter(row[3] for row in rows).most_common()),
        "by_effect": dict(Counter(row[4] for row in rows).most_common()),
        "top_grantees": [[t, _short(g), n] for (t, g), n in
                         Counter((row[0], row[1]) for row in live).most_common(top)],
        "duplicates": {"pairs": sum(1 for n in pairs.values() if n > 1),
                       "extra_grants": sum(n - 1 for n in pairs.values() if n > 1)},
        "orphans": orphans,
        "on_containers": on_containers,
        "on_members": on_members,
        "redundant_member_grants": redundant,
        "top_origin_containers": [[_short(src), n, members(src)]
                                  for src, n in by_origin.most_common(top)],
    }


def _print(c: Dict[str, Any]) -> None:
    w = sys.stdout.write
    w("grants %d (active %d); artifacts %d\n" % (c["grants"], c["active"], c["artifacts"]))
    for key in ("by_grantee_type", "by_state", "by_effect"):
        w("%s: %s\n" % (key, ", ".join("%s %d" % kv for kv in c[key].items())))
    w("active grants on containers %d, on members %d, orphans %d\n"
      % (c["on_containers"], c["on_members"], c["orphans"]))
    w("redundant member grants (the origin container already gives the user admin) %d\n"
      % c["redundant_member_grants"])
    w("duplicates: %d resource-grantee pairs, %d extra grants\n"
      % (c["duplicates"]["pairs"], c["duplicates"]["extra_grants"]))
    w("top grantees (type, id, active grants):\n")
    for t, i, n in c["top_grantees"]:
        w("  %-10s %-8s %d\n" % (t, i, n))
    w("top origin containers (id, member grants, members):\n")
    for src, n, m in c["top_origin_containers"]:
        w("  %-8s %7d %7d\n" % (src, n, m))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="grant_census", description=__doc__.split("\n\n")[0])
    ap.add_argument("--path", default=None,
                    help="lattice file (default: $%s, else %s)" % (_ENV, DEFAULT_LATTICE_PATH))
    ap.add_argument("--top", type=int, default=TOP, help="rows in each top list")
    ap.add_argument("--json", action="store_true", help="the counts as JSON")
    args = ap.parse_args(argv)
    path = args.path or os.getenv(_ENV) or str(DEFAULT_LATTICE_PATH)
    if not os.path.exists(path):
        sys.stderr.write("grant_census: no lattice at %s\n" % path)
        return 2
    conn = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    try:
        c = census(conn, args.top)
    finally:
        conn.close()
    if args.json:
        json.dump(c, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        _print(c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
