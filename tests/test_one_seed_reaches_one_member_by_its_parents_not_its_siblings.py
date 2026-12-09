"""One seed and one candidate under it, as a Key held to its Board asks of each ticket it reads
(`dependencies.within_job_reach`): the walk reads the candidate's parents, not the seed's members.
On a frontier tie the up walk goes first, since a node has few parents and a container may have
tens of thousands of members (B-6875: a Key's every read under a 20,000-member collection took
326 ms reading them all; up first, 2.7 ms)."""
from __future__ import annotations

from mantle.search.mantle import diamond


def test_a_member_under_a_wide_seed_is_reached_by_one_read_up(monkeypatch):
    members = [f"t{i}" for i in range(5000)]
    out = {"board": members}
    into = {m: ["board"] for m in members}
    reads = []

    def neighbours(db, front, action, *, direction, deny=False, **_):
        reads.append((direction, len(front)))
        graph = out if direction == "out" else into
        return {n: list(graph.get(n, ())) for n in front}
    monkeypatch.setattr(diamond.db_store, "cone_neighbours", neighbours)

    walk = diamond.Reach(None, ["board"], "read")
    assert walk.of({"t42"}) == {"t42"}
    assert walk.of({"elsewhere"}) == set()
    assert ("out", 1) not in reads and all(d == "in" for d, _ in reads)
