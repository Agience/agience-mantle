"""Only the diamond resolver turns grants into access.

Access has one method: `search/mantle/lightcone.py` reads a principal's grants and
`search/mantle/diamond.py` answers which artifacts they reach. A module that reads the grant ledger
itself and decides from what it finds is a second method, free to disagree with the first, and the
disagreement is silent: one path refuses what another allows.

This scan reads every module in `src/mantle` and fails on any call to a grant reader, by its name or an
alias (`get_active_grants_for_*`, `_grant_docs_by*`, `_grant_docs_on`, `active_reach_grants`,
`grant_reach`), from a function that is neither the resolver, the ledger that stores grants, nor
grant management (issue, revoke, list, look up an invite or a grant key, provision, replicate). It
names the module, the function and the line.
"""
from __future__ import annotations

import ast
import pathlib
import re

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "mantle"

READER = re.compile(r"^(get_active_grants_for_\w+|_grant_docs_by\w*"
                    r"|active_reach_grants(_on)?|grant_reach)$")

#: Where reading grants is the job. A module path allows every function in it; `module::function`
#: allows one.
ALLOWED = {
    # The resolver: the one method.
    "search/mantle/lightcone.py",
    "search/mantle/diamond.py",
    # The ledger: where grants are stored, indexed and read.
    "db/lattice_api.py",
    "db/schema.py",
    "db/backend.py",
    # Grant management: issue, revoke, list, invites and grant keys.
    "services/grant_service.py::_lookup_active_invite",
    "services/grant_key_service.py",
    # A person lists the grants that name them or their groups: what is shared with them, shown,
    # not a decision on access.
    "routers/grants_router.py::_grants_to_list",
    # The collapse pass lists a person's own grants to revoke those containment covers; whether
    # each is covered is diamond's answer (`Visible`, `lightcone.held_up_chain`).
    "system/collapse_grants.py::_held",
    # A share to a person finds the grants it wrote to that person's principals, to revoke those
    # an unjoin ends and to extend it to a sign-in joined later: grant management, not a decision
    # on access.
    "services/person_share.py::_active_to",
    # A sharing zone finds the grants it made (via_zone), to revoke those a change or a delete no
    # longer owes and to add those it now owes: grant management, not a decision on access.
    "services/zones.py::_made_by",
    # Provisioning makes a grant only where none is held, and revokes the seed grants.
    "services/seed_provisioning/platform_operators.py",
    "services/seed_provisioning/user_provisioning.py",
    "system/manage_seed.py",
    # A home node is sent its owner's grant rows as rows: replication, not a decision.
    "mesh/home_lane.py::lane_rows",
    # The one-way copy into the core reads a person's grants to carry them over: a copy, not a
    # decision.
    "core/migrate.py::migrate",
    # Whether a new collection has any grant yet, for the create base case: existence, not reach.
    "search/mantle/oracle.py::LightConeGrantVerifier.has_grants",
}


def _readers(source: str):
    """`(function, name, line)` for each call `source` makes to a grant reader, under its own name
    or an alias it is imported as. `function` is the enclosing top-level function or
    `Class.method`, `<module>` outside one."""
    tree = ast.parse(source)
    aliases = {a.asname: a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for a in node.names if a.asname and READER.match(a.name)}
    out = []

    def visit(node, where):
        for child in ast.iter_child_nodes(node):
            here = where
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if where == "<module>":
                    here = child.name
                elif isinstance(node, ast.ClassDef) and "." not in where:
                    here = f"{where}.{child.name}"
            if isinstance(child, ast.Call):
                f = child.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                name = aliases.get(name, name)
                if name and READER.match(name):
                    out.append((here, name, child.lineno))
            visit(child, here)

    visit(tree, "<module>")
    return out


def _scan(root: pathlib.Path):
    """`{module::function: [(name, line), ...]}` for every grant reader under `root`, tests
    excluded."""
    found: dict = {}
    for path in sorted(root.rglob("*.py")):
        if path.name.startswith("test_") or "tests" in path.relative_to(root).parts:
            continue
        rel = path.relative_to(root).as_posix()
        for where, name, line in _readers(path.read_text(encoding="utf-8", errors="replace")):
            found.setdefault(f"{rel}::{where}", []).append((name, line))
    return found


def _covered(key: str, table) -> str | None:
    module = key.split("::", 1)[0]
    if key in table:
        return key
    if module in table:
        return module
    # A class entry covers its methods; a method entry is only ever matched exactly.
    for entry in table:
        if "::" in entry and "." not in entry.split("::", 1)[1] and key.startswith(entry + "."):
            return entry
    return None


def _offences(found):
    return sorted(f"{key} calls {name} (line {line})"
                  for key, calls in found.items()
                  if _covered(key, ALLOWED) is None
                  for name, line in calls)


def test_no_module_outside_the_resolver_turns_grants_into_access():
    offences = _offences(_scan(SRC))
    assert offences == [], (
        "these read the grant ledger to decide access outside the diamond resolver "
        "(search/mantle/lightcone.py, diamond.py); answer from LightConeResolver instead, or, "
        "for grant management, add the function to ALLOWED with why:\n  " + "\n  ".join(offences))


def test_the_guard_blocks_a_planted_call(tmp_path):
    planted = tmp_path / "services" / "new_feature.py"
    planted.parent.mkdir(parents=True)
    planted.write_text(
        "from mantle.db import lattice_api as la\n"
        "\n"
        "def may_open(db, user, artifact):\n"
        "    return bool(la.get_active_grants_for_principal_resource(db, user, artifact))\n"
        "\n"
        "class Gate:\n"
        "    def check(self, db, user, rid):\n"
        "        from mantle.db.backend import _grant_docs_by_pair as seek\n"
        "        return seek(db, user, rid)\n",
        encoding="utf-8")
    offences = _offences(_scan(tmp_path))
    assert offences == [
        "services/new_feature.py::Gate.check calls _grant_docs_by_pair (line 9)",
        "services/new_feature.py::may_open calls get_active_grants_for_principal_resource (line 4)",
    ]
