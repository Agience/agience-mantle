"""Who a principal's grants reach is decided in one place: `search.mantle.diamond`, through
`search.mantle.lightcone`, which reads the seeds and holds the cone diamond walks.

A function that reads the grant reach index, reads a resource's or a grantee's grants, or walks the
light cone itself is a second opinion about reach, and two opinions that disagree hand out a key the
read gate would refuse. This test reads every module of the package for a use of the names below,
under its own name or an alias it is imported as, and fails on any function outside the resolver
that uses one.

`LISTING` lists the functions that read grants to manage them, not to decide what anyone reaches:
a resource's grants listed for its admin, a credential's own grant looked up by its token, a seed
that makes a grant only where none is held. Each carries its reason, so a listing is never read as
a decision, and it is held to its names: a function that no longer uses one of them fails here too,
so the list never outlives the code.

`SEEDS` lists the functions that read a caller's grants only to hand them to diamond as its seeds,
once per request, so diamond still decides. Each carries its reason and is held to its names too.
"""
# reads: tree
from __future__ import annotations

import ast
import sys
from pathlib import Path

#: The grant reach reads, the grant reads by resource or grantee, and the light-cone walks.
NAMES = frozenset({
    "active_reach_grants",
    "active_reach_grants_on",
    "active_holders_on",
    "get_active_collection_ids_for_user",
    "list_cone_descendants",
    "cone_neighbours",
    "contains_ancestors",
    "light_cone",
    "denied_from_above",
    "origin_chain",
    "get_grants_for_collection",
    "get_active_grants_for_principal_resource",
    "get_active_grants_for_grantee",
    "get_grants_for_grantee",
    "grants_by_resource",
})

#: The resolver, and the store that defines and exports the reads.
RESOLVER = frozenset({
    "mantle/search/mantle/diamond.py",
    "mantle/search/mantle/lightcone.py",
    "mantle/db/lattice_api.py",
    "mantle/db/backend.py",
})

#: Functions that read grants to manage them, never to decide reach: `module::function` ->
#: (names, reason).
LISTING = {
    "mantle/core/share_preview.py::_grantees":
        ({"get_grants_for_collection"},
         "lists the grants on a core node and its parents for the owner to see before sharing it"),
    "mantle/routers/grants_router.py::_grants_to_list":
        ({"get_grants_for_collection", "get_grants_for_grantee", "get_active_grants_for_grantee"},
         "lists a resource's grants, or a grantee's on the resources the caller administers, "
         "for that admin to manage, or the caller's own grants: what is shared with them"),
    "mantle/services/grant_key_service.py::list_members":
        ({"get_active_grants_for_grantee"}, "lists a key's members for the person who holds it"),
    "mantle/services/grant_key_service.py::authenticate":
        ({"get_active_grants_for_grantee"},
         "finds a key's own grant by its token; what it reaches is resolved after, by diamond"),
    "mantle/services/grant_service.py::_lookup_active_invite":
        ({"get_active_grants_for_grantee"}, "finds an invite by its claim token"),
    "mantle/routers/artifacts_router.py::use_credential":
        ({"get_grants_for_collection"},
         "names the grant request a persona's refused Read waits on; the Read is decided by "
         "check_access"),
    "mantle/services/seed_provisioning/platform_email.py::ask_for_read":
        ({"get_grants_for_collection"},
         "provisioning asks for a persona's Read only where none is held or asked for"),
    "mantle/services/seed_provisioning/platform_operators.py::_root_at_origin":
        ({"get_active_grants_for_principal_resource"},
         "provisioning makes a grant only where none is held"),
    "mantle/services/seed_provisioning/user_provisioning.py::_platform_holds":
        ({"get_active_grants_for_principal_resource"},
         "provisioning makes the platform's grant only where none is held"),
    "mantle/system/collapse_grants.py::_held":
        ({"active_reach_grants"},
         "lists a person's own grants for the collapse pass to revoke those containment covers; "
         "whether each is covered is diamond's answer (`Visible`, `lightcone.held_up_chain`)"),
    "mantle/system/manage_seed.py::action_revoke":
        ({"get_active_grants_for_principal_resource"}, "the operator revokes the seed grants"),
    "mantle/system/people_to_signups.py::_member_of":
        ({"get_grants_for_collection"}, "finds which member an old People card was made for"),
    "mantle/system/people_to_signups.py::_member_grants":
        ({"get_grants_for_collection"}, "lists the grants the pass revokes on an old People card"),
    "mantle/core/migrate.py::migrate":
        ({"active_reach_grants"},
         "copies a person's grants into the core once, collapsed; the core's reach decides after"),
    "mantle/services/work_queue.py::roles_held":
        ({"grants_by_resource"},
         "names the update grants the caller holds on a collection, once visible_of says it reaches it"),
}

#: Functions that read a caller's grants only as diamond's seeds: `module::function` -> (names, reason).
SEEDS = {
    "mantle/services/dependencies.py::check_access":
        ({"grants_by_resource"},
         "reads the caller's grants once per request, its key's issuers' too, and hands them to "
         "diamond.Visible as its allow and deny seeds; diamond decides"),
}

SRC = Path(__file__).resolve().parents[1] / "src"


def _used(source: str) -> dict:
    """`{function: names}` for each use `source` makes of a guarded name, by its own name or an
    alias it is imported as. `function` is the enclosing top-level function or `Class.method`,
    `<module>` outside one. An import alone is no use."""
    tree = ast.parse(source)
    aliases = {a.asname: a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for a in node.names if a.asname and a.name in NAMES}
    found: dict = {}

    def visit(node, where):
        for child in ast.iter_child_nodes(node):
            here = where
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if where == "<module>":
                    here = child.name
                elif isinstance(node, ast.ClassDef) and "." not in where:
                    here = f"{where}.{child.name}"
            name = (child.id if isinstance(child, ast.Name)
                    else child.attr if isinstance(child, ast.Attribute) else None)
            name = aliases.get(name, name)
            if name in NAMES:
                found.setdefault(here, set()).add(name)
            visit(child, here)

    visit(tree, "<module>")
    return found


def _uses() -> dict:
    root = sys.modules[__name__].SRC
    out = {}
    for path in sorted((root / "mantle").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if path.name.startswith("test_") or rel in RESOLVER:
            continue
        for where, names in _used(path.read_text(encoding="utf-8")).items():
            out[f"{rel}::{where}"] = names
    return out


def _known():
    return {**{k: v[0] for k, v in LISTING.items()}, **{k: v[0] for k, v in SEEDS.items()}}


def test_no_function_outside_the_resolver_decides_reach():
    known = _known()
    new = {k: sorted(n) for k, n in _uses().items() if k not in known or not n <= known[k]}
    assert not new, (
        "these functions read grants or walk the light cone outside diamond; ask "
        "LightConeResolver (visible_of, resolve) instead: %s" % new)


def test_the_lists_name_only_what_is_still_there():
    uses = _uses()
    stale = {k: sorted(n - uses.get(k, set())) for k, n in _known().items()
             if n - uses.get(k, set())}
    assert not stale, "remove these from LISTING or SEEDS, they no longer use the names: %s" % stale


def test_a_use_is_a_listing_or_a_seed_never_both():
    assert not set(LISTING) & set(SEEDS)
    assert all(r for _n, r in LISTING.values()) and all(r for _n, r in SEEDS.values())


def test_the_guard_sees_a_walk_outside_the_resolver():
    probe = ("from mantle.db.lattice_api import list_cone_descendants as walk\n"
             "def f(db):\n    return db_store.light_cone(db, 'n', 'read'), walk(db, 'n')\n")
    assert _used(probe) == {"f": {"light_cone", "list_cone_descendants"}}


def test_a_light_cone_call_outside_the_resolver_fails_the_guard(monkeypatch, tmp_path):
    pkg = tmp_path / "mantle" / "services"
    pkg.mkdir(parents=True)
    (pkg / "rogue.py").write_text(
        "from mantle.db import backend\n"
        "def reaches(node):\n"
        "    return 'r' in backend.light_cone(backend.store_handle(), node, 'read')\n",
        encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "SRC", tmp_path)
    try:
        test_no_function_outside_the_resolver_decides_reach()
    except AssertionError as e:
        assert "mantle/services/rogue.py::reaches" in str(e) and "light_cone" in str(e)
    else:
        raise AssertionError("a light_cone call outside the resolver passed the guard")
