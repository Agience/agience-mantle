"""Origin's reach rules (`prism.trust.reach`) and Mantle's diamond give the same answer on every
generated graph.

Origin co-signs and releases keys by `prism.trust.reach.Reach`, walked up from the node asked; the
read gate decides by `diamond.Visible`, walked from both ends over the lattice store. They hold one
rule written twice:

- an allow reaches down every `contains` edge, the creation edge or a link, whose mask carries the
  action;
- a deny reaches down every creation edge whatever it conducts, and down every link that carries
  the action, and beats every allow.

A divergence hands out a key the read gate refuses, or the reverse. This file generates small
graphs from a fixed seed: creation edges forming a forest and links in any direction, cycles
included, each edge with a `propagate` mask drawn from every shape the column holds. Each graph is
written through Mantle's own store and read back into a `MemoryReplica`, so both sides see the
edges the store kept. For each grant set (allows and denies on random nodes), every node and
action is asked of both: `Visible.of` against `Reach.reaches`, and `Visible.denied` against
`Reach.denied_at`.

`test_a_planted_divergence_fails_the_comparison` breaks Origin's deny rule on purpose (a deny no
longer carried down a link) and requires the comparison to see it, so a comparison that compares
nothing cannot pass.
"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

import pytest

from mantle.db import lattice_api
from mantle.entities.artifact import Artifact
from mantle.search.mantle.diamond import Visible
from prism.trust import reach as origin_reach

pytestmark = pytest.mark.usefixtures("content_keys")

SEED = 5327
GRAPHS = 100
GRANT_SETS = 20                     # GRAPHS * GRANT_SETS generated cases
ACTIONS = ("read", "update", "share")
SUBJECT = "u-1"

#: Every shape the `propagate` column holds: unrestricted, nothing, single and paired actions.
MASKS = (None, None, [], ["read"], ["update"], ["share"], ["read", "update"],
         ["read", "share"], ["update", "share"])


def _art(db, aid):
    lattice_api.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id="", name=aid,
                                             content="x", created_by=SUBJECT,
                                             modified_by=SUBJECT))


def _graph(tmp_path, rng: random.Random, index: int):
    """One generated graph, written through Mantle's store: its database and node ids."""
    db = lattice_api.LatticeDatabase(str(tmp_path / ("g%d.db" % index)), origin="node-a")
    nodes = ["g%dn%d" % (index, i) for i in range(rng.randint(4, 9))]
    for n in nodes:
        _art(db, n)
    written = set()
    for i, child in enumerate(nodes[1:], start=1):
        if rng.random() < 0.75:            # a creation edge from an earlier node: a forest
            parent = rng.choice(nodes[:i])
            lattice_api.add_artifact_to_collection(db, parent, child, origin=True,
                                                   propagate=rng.choice(MASKS))
            written.add((parent, child))
    for _ in range(rng.randint(0, len(nodes) + 2)):
        src, dst = rng.sample(nodes, 2)    # a link, either direction, cycles allowed
        if (src, dst) in written:
            continue
        lattice_api.add_artifact_to_collection(db, src, dst, origin=False,
                                               propagate=rng.choice(MASKS))
        written.add((src, dst))
    return db, nodes


def _edges(db, nodes) -> Dict[Tuple[str, str], dict]:
    """The `contains` edges the store holds among `nodes`, as `MemoryReplica.edges`."""
    out = {}
    for n in nodes:
        for e in db.graph.edges_of(n, label=lattice_api._CONTAINS, direction="out") or []:
            out[(str(e.get("src")), str(e.get("dst")))] = {
                "origin": bool(lattice_api._eprop(e, "is_origin")),
                "propagate": lattice_api._prop_mask(e),
            }
    return out


def _grant_set(rng: random.Random, nodes) -> List[Tuple[str, str, frozenset]]:
    """(resource, effect, actions) for one to four grants the subject holds."""
    out = []
    for _ in range(rng.randint(1, 4)):
        actions = frozenset(a for a in ACTIONS if rng.random() < 0.5) or {rng.choice(ACTIONS)}
        effect = "allow" if rng.random() < 0.65 else "deny"
        out.append((rng.choice(nodes), effect, frozenset(actions)))
    return out


def _seeds(grants, action, effect):
    return sorted({r for r, e, acts in grants if e == effect and action in acts})


def _divergences(tmp_path) -> Tuple[int, List[str]]:
    """Every generated case asked of both sides: the number of cases, and each disagreement."""
    rng = random.Random(SEED)
    cases, found = 0, []
    for index in range(GRAPHS):
        db, nodes = _graph(tmp_path, rng, index)
        edges = _edges(db, nodes)
        try:
            for _ in range(GRANT_SETS):
                grants = _grant_set(rng, nodes)
                cases += 1
                replica = origin_reach.MemoryReplica(
                    edges=edges,
                    grants={"g%d" % i: origin_reach.Grant(
                        id="g%d" % i, grantee_id=SUBJECT, grantee_type="user", resource_id=r,
                        actions=acts, effect=e) for i, (r, e, acts) in enumerate(grants)})
                origin = origin_reach.Reach(replica)
                for action in ACTIONS:
                    visible = Visible(db, _seeds(grants, action, "allow"),
                                      _seeds(grants, action, "deny"), action)
                    seen, denied = visible.of(nodes), visible.denied(nodes)
                    for n in nodes:
                        theirs = origin.reaches(SUBJECT, n, action)
                        if (n in seen) != theirs:
                            found.append(f"graph {index}, {action} on {n}: diamond "
                                         f"{n in seen}, Origin {theirs}; grants {grants}; "
                                         f"edges {edges}")
                        theirs = origin.denied_at(SUBJECT, n, action)
                        if (n in denied) != theirs:
                            found.append(f"graph {index}, {action} denied at {n}: diamond "
                                         f"{n in denied}, Origin {theirs}; grants {grants}; "
                                         f"edges {edges}")
        finally:
            db.close()
    return cases, found


def test_origin_and_the_diamond_agree_on_every_generated_case(tmp_path):
    cases, found = _divergences(tmp_path)
    assert cases == GRAPHS * GRANT_SETS == 2000
    assert not found, "%d divergences, first: %s" % (len(found), found[0])


def test_the_generated_graphs_exercise_both_rules(tmp_path):
    """The generator makes what the rules differ on: links, masks that block an action, denies
    that reach below an allow, and nodes each side reaches and refuses."""
    rng = random.Random(SEED)
    links = blocked = 0
    for index in range(GRAPHS):
        db, nodes = _graph(tmp_path, rng, index)
        try:
            for e in _edges(db, nodes).values():
                links += not e["origin"]
                blocked += not origin_reach.Mask.from_propagate(e["propagate"]).allows("read")
        finally:
            db.close()
        for _ in range(GRANT_SETS):
            _grant_set(rng, nodes)
    assert links > 200 and blocked > 200


def test_a_planted_divergence_fails_the_comparison(tmp_path, monkeypatch):
    """Origin's deny no longer carried down a link: the comparison must see it."""

    def creation_edges_only(self, node_id, action, deny):
        cur, seen = str(node_id), set()
        while cur and cur not in seen:
            if cur in deny:
                return True
            seen.add(cur)
            parent = self.origin_parent(cur)
            cur = str(parent[0] or "") if parent else ""
        return False

    monkeypatch.setattr(origin_reach.Reach, "_denied_by", creation_edges_only)
    _, found = _divergences(tmp_path)
    assert found, "a deny Origin does not carry down a link went unnoticed"
