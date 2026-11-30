"""Two shards compare by address prefix and descend only where digests differ (B-874)."""
from __future__ import annotations

from mantle.mesh.address_tree import AddressTree, changed_entries, diff, of_manifest
from mantle.mesh.manifest import build_manifest, entry_address

OWNER = bytes(range(32))
ITEMS = {"art-%03d" % i: ("entry %d of the shared collection" % i).encode() for i in range(300)}


def counted(tree):
    asked = []

    def fetch(prefix):
        asked.append(prefix)
        return tree.node(prefix)
    return fetch, asked


def test_two_shards_with_the_same_collection_have_equal_roots_and_exchange_one_digest():
    a = build_manifest("region-a", 1, "auth", ITEMS, address_key=OWNER)
    b = build_manifest("region-b", 4, "auth", dict(reversed(list(ITEMS.items()))), address_key=OWNER)
    ta, tb = of_manifest(a.items), of_manifest(b.items)
    assert ta.root == tb.root
    fetch, asked = counted(tb)
    assert diff(ta, fetch) == [] and asked == [""]


def test_one_changed_entry_is_found_by_descending_only_its_prefix_path():
    a = build_manifest("region-a", 1, "auth", ITEMS, address_key=OWNER)
    changed = dict(ITEMS, **{"art-117": b"entry 117, edited"})
    b = build_manifest("region-a", 2, "auth", changed, address_key=OWNER)
    ta, tb = of_manifest(a.items), of_manifest(b.items)
    assert ta.root != tb.root
    fetch, asked = counted(tb)
    assert changed_entries(a.items, b.items, fetch) == ["art-117"]
    old, new = entry_address(OWNER, ITEMS["art-117"]), entry_address(OWNER, changed["art-117"])
    assert diff(ta, tb.node) == sorted([old, new])
    # Every node asked for is the root or a child of a node on the old or new address's path.
    assert all(p == "" or old.startswith(p[:-1]) or new.startswith(p[:-1]) for p in asked)
    assert len(asked) < len(tb.nodes) // 4


def test_an_added_entry_and_an_empty_shard():
    t = AddressTree(["ab" + "0" * 62, "ac" + "0" * 62])
    more = AddressTree(["ab" + "0" * 62, "ac" + "0" * 62, "ad" + "1" * 62])
    assert diff(t, more.node) == ["ad" + "1" * 62]
    assert diff(AddressTree([]), t.node) == sorted(["ab" + "0" * 62, "ac" + "0" * 62])
    assert AddressTree([]).root == AddressTree(["", None]).root
