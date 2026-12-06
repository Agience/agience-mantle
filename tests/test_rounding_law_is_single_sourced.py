"""One rounding law, and no second copy of it in mantle's search surface.

`prism.rounding` holds the forward-error bound for floating-point summation, `ε · Σ · n`, on
prism's dependency-free base — stdlib only, no numpy, no extra. Mantle's search surface consumes it
rather than carrying its own copy, since a local copy of the derivation risks drifting from
`prism.rounding`'s.

Naming a duplicate does not stop it drifting, so this suite guards against a copy of the law
appearing anywhere under `src/mantle/search`, via AST rather than grep, since several docstrings
here discuss the formula in prose.
"""
from __future__ import annotations

import ast
import pathlib


SEARCH = pathlib.Path(__file__).resolve().parents[1] / "src" / "mantle" / "search"


# ═════════════════════════════════════════════════════════════════════════════════════════════
# 2 · The reappearance guard — AST, not grep
# ═════════════════════════════════════════════════════════════════════════════════════════════

#: Every site under `src/mantle/search` allowed to touch a machine epsilon, with what it models.
#:
#: The annotation is the point, not the membership: these are not all the same bound, and merging
#: them would be worse than leaving them separate — a derivation can be exactly as wrong as a
#: constant if it models the wrong error. A new entry means stating the model.
ALLOWED = {
    ("anchors/crosswalk.py", "is_isometry"):
        "READ ONLY — reads float32's epsilon and hands it to `prism.rounding."
        "accumulated_rounding`, which holds the law and states the model. The dtype is the caller's to know, the band is not the caller's "
        "to compute. ACCUMULATION — each entry of `MᵀM` is a sum of `dim_in` products, so "
        "`n_operations = dim_in`, `total = 1.0` (the compared quantity is a deviation from the "
        "identity, unit-magnitude). Bit-identical to the `eps32 * dim_in` it replaced.",
    ("mantle/proximity.py", "covering_radius"):
        "READ ONLY — reads float64's epsilon and hands it to `prism.rounding."
        "accumulated_rounding`. ACCUMULATION — a squared distance and the two squared norms "
        "behind its triangle bound are each a sum of `dim` non-negative squares, so the radius "
        "the probe is asked for is widened by the forward error of those sums.",
}

_EPS_NAMES = {"eps", "_eps", "epsilon", "_epsilon", "EPS", "EPSILON"}


def _enclosing(tree: ast.AST) -> dict[int, str]:
    owner: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for line in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                owner.setdefault(line, node.name)
    return owner


def _mentions_epsilon(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in _EPS_NAMES:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in _EPS_NAMES:
            return True
    return False


def _epsilon_sites(root: pathlib.Path) -> dict[tuple[str, str], list[int]]:
    """Two detectors over one tree, because a copy of the law can arrive either way:

      · a multiplication mentioning an epsilon anywhere inside it — what writing the law out looks
        like, whatever the local variable happens to be called;
      · a read of machine epsilon (`finfo(...).eps`) — where the value a hand-written law needs can
        enter this subtree at all.

    What it cannot catch: a copy that receives `eps` as a parameter under some other name and is
    fed from an already-allowed read. The read sites are enumerated, so such a copy still has to
    appear in a diff beside one of them.

    Scoped to `src/mantle/search` rather than the whole package."""
    found: dict[tuple[str, str], list[int]] = {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        owner = _enclosing(tree)
        rel = str(path.relative_to(root)).replace("\\", "/")
        for node in ast.walk(tree):
            hit = False
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                hit = _mentions_epsilon(node)
            elif isinstance(node, ast.Attribute) and node.attr in ("eps", "epsilon"):
                hit = True
            if hit:
                found.setdefault((rel, owner.get(node.lineno, "<module>")), []).append(node.lineno)
    return found


def test_no_second_implementation_of_the_rounding_law_exists_in_the_search_surface() -> None:
    """The guard is AST rather than grep, because several docstrings here discuss `ε · Σ · n` in
    prose — a textual search would match the prose, and tuning it until it stops matching the prose
    would leave it guarding nothing.

    What it guards against: someone needing a noise band, not knowing `prism.rounding` exists (or
    not wanting the import), and writing `eps * energy * n` locally. Such a copy can agree with the
    law on the day it is written and drift later."""
    sites = _epsilon_sites(SEARCH)
    unexpected = {k: v for k, v in sites.items() if k not in ALLOWED}
    assert not unexpected, (
        "an epsilon expression appeared outside the enumerated sites:\n"
        + "\n".join(f"  {f}:{ls} in {fn}()" for (f, fn), ls in sorted(unexpected.items()))
        + "\n\nIf it is the accumulation bound, call `prism.rounding` instead of writing it again. "
          "If it is a DIFFERENT bound, add it to ALLOWED with the error model it assumes — "
          "accumulation, cancellation, rank or representation.")
    assert set(ALLOWED) <= set(sites), (
        f"ALLOWED names sites that no longer exist: {sorted(set(ALLOWED) - set(sites))}. An "
        f"allow-list that has drifted from the tree stops being evidence about it.")


def test_the_guard_fires_on_a_seeded_copy(tmp_path: pathlib.Path) -> None:
    """The control: a guard that has never been seen to fire is indistinguishable from no guard,
    and this one concludes from an absence, so it must be shown that it can speak."""
    (tmp_path / "sneaky.py").write_text(
        "def _float_noise(W, energy, splits=1):\n"
        "    eps = 2.220446049250313e-16\n"
        "    terms = 1 + 3 * max(1, int(splits))\n"
        "    elems = int(W.size) * (1 + 2 * max(1, int(splits)))\n"
        "    return eps * max(float(energy), 0.0) * float(terms + elems)\n",
        encoding="utf-8")
    sites = _epsilon_sites(tmp_path)
    assert ("sneaky.py", "_float_noise") in sites, (
        f"the scanner did not find a verbatim copy of the deleted law, so its silence on the real "
        f"tree means nothing. It saw: {sorted(sites)}")
