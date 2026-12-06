#!/usr/bin/env python3
"""manage_anchors.py — load and inspect the MANTLE AnchorSet.

The AnchorSet is the shared coordinate system (see
`.dev/features/mantle-canonical-architecture.md` §3). Every vector is routed against it: a chunk
lands in the cell of its nearest anchor, a query fans out to its nearest anchors. It is what makes
one node's cells comparable with another's, which is why a **client seeds it** — the set arrives
as a file the client authored, and every node admits the same one.

Mantle does not derive, grow, reconcile or crosswalk a coordinate system, and that is deliberate.
Anchors are vectors, this process runs no model (the no-models rule), and anchors fitted locally
would mint region ids no peer computes. So the whole contract is three steps: seed a set, supply a
query vector in that set's space, get ranked results. This command is step one.

What stays dark without a set. The AnchorSet is the semantic arm's on switch, and a node nobody
has seeded has none. Until one is loaded:

    an artifact write        indexed LEXICALLY; the vector arm returns `skipped` and warns
    POST /artifacts/recall   narrows on the terms, then answers in QUERY-COVERAGE order —
                             `ordering: "coverage"`, each score the count of query stems matched
    the same call + `vector` the vector validates, reaches the ranker, and routes nowhere

Every one of those is a node reporting itself healthy. `--action inspect` below is how you tell
the two states apart before anything depends on the answer.

Run as `mantle-anchors` (`mantle.scripts.anchors`: load, replace, show, drop, against
`--data-dir`), or as `python -m mantle.system.manage_anchors --action <action>`. KEYS_DIR must
already hold a keyset — every action runs as the platform system principal, which is derived from it.

Actions
-------
load     Admit an AnchorSet from its single-file JSON form (`--path`), preserving every anchor
         id. Verifies each id against its own content and refuses the file whole if any
         disagrees. Idempotent — re-running writes nothing.
inspect  Show each live AnchorSet (count, model, fingerprint, sample anchors), the default space
         first, or report that this node has none. `--space` shows one.
drop     Stop serving one space (`--space`): its set is no longer loaded, its geometry row goes
         and its cells are deleted. Refused for the default space.

Several spaces
--------------
A node serves one AnchorSet per embedding space, up to MANTLE_MAX_SPACES (default 2). Loading a
set in a new space adds it beside the others; a query picks the set by its `space_id`, and a
call that names none reads MANTLE_DEFAULT_SPACE (else the first set loaded). A re-embed with no
downtime: load the new space's set, write each artifact's vector in the new space (the old one
stays), set MANTLE_DEFAULT_SPACE to the new space, then `--action drop --space OLD`.

"""

import argparse
import logging

from mantle.search.anchors import (
    AnchorSet,
    AnchorSetCorrupt,
    get_anchor_repo,
    get_live_anchorset,
)
from mantle.search.anchors import store as anchor_store

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s  %(message)s", datefmt="%H:%M:%S"
)
logger = logging.getLogger("manage_anchors")

#: How many anchors a listing names individually before summarising the rest. One number, for
#: every listing in this CLI. Purely how much scrolls past a human; a different value would be
#: right only if these reports were being parsed by something, in which case the answer is a file,
#: not a cap.
_LISTED = 12


def _fingerprint(aset) -> str:
    """The set's fingerprint — imported here so `--help` costs nothing but argparse."""
    from mantle.search.anchors import anchorset_fingerprint
    return anchorset_fingerprint(aset)


def action_replace(path: str, dry_run: bool) -> None:
    """Make the set in `path` THE set: remove what is there, then admit this one.

    `load` adds, which grows a set rather than correcting one: a corrected 16-anchor set loaded
    over an existing 21 produces 37, with the superseded regions still routing, the command
    reporting "37 anchors in the store (37 new)", and every later query answering 200 out of a
    coordinate system nobody chose. This action is the way back from a mis-seed.

    It invalidates every cell. An anchor id is the cluster id, so a different set is a different
    coordinate system: existing cells were written under the old regions and are not comparable
    with anything routed under the new ones. `/status` reports it — `matches_cells` goes false and
    `indexed_fingerprint` stops equalling `fingerprint` — and the fix is to reindex, the same
    instruction `load` ends with and a heavier one here.

    The file is verified BEFORE anything is removed. `AnchorSet.load` recomputes every id from
    its own content and refuses the file whole if one disagrees, so a corrupt file cannot leave
    the node with no set at all — the failure mode a delete-then-load ordering would invite.
    """
    if not path:
        raise SystemExit(
            "--path is required for replace. It is the AnchorSet JSON your client wrote with "
            "`AnchorSet.save`, e.g. `--action replace --path anchors.json`."
        )
    try:
        aset = AnchorSet.load(path)
    except AnchorSetCorrupt as e:
        raise SystemExit(f"REFUSED: {e}") from None
    except (OSError, ValueError) as e:
        raise SystemExit(f"REFUSED: {path} is not a readable AnchorSet file: {e}") from None

    served = anchor_store.live_spaces()
    if aset.model_id in served and aset.model_id != anchor_store._first_space:
        repo = get_anchor_repo(aset.model_id)
    elif aset.model_id in served or len(served) <= 1:
        # The first set's space, or a node with one space at most: the first collection.
        repo = get_anchor_repo()
    else:
        raise SystemExit(
            f"REFUSED: this node serves {', '.join(served)}, and {aset.model_id!r} is none of "
            f"them. `replace` changes one served space's set; `load` adds a space.")
    before = repo.count()
    logger.info("AnchorSet in %s: %d anchors, model=%s, dim=%d", path, len(aset), aset.model_id,
                aset.dim)
    logger.info("  fingerprint %s", _fingerprint(aset))
    logger.info("  this REPLACES %d anchor(s) already in the store", before)
    if dry_run:
        logger.info("[DRY-RUN] verified; nothing removed and nothing written.")
        return

    removed = repo.clear()
    logger.info("  removed %d", removed)

    def _progress(done: int, total: int) -> None:
        logger.info("  ... %d/%d anchors", done, total)

    try:
        repo.bulk_add(aset.anchors, progress=_progress)
    except AnchorSetCorrupt as e:
        raise SystemExit(f"REFUSED: {e}") from None

    from mantle.search.anchors import reset_anchorset
    reset_anchorset()
    logger.info("Replaced: %d anchors in the store (was %d). Ids preserved from the file.",
                repo.count(), before)
    logger.info("Send queries with space_id=%s; any other space is refused by name.",
                aset.model_id)
    logger.info("⚠ REINDEX NOW. Every cell was written under the old regions and routes into a "
                "coordinate system this set does not have; `/status` reports matches_cells false "
                "until they are rewritten.")


def action_load(path: str, dry_run: bool) -> None:
    """Admit an AnchorSet from `path`, ids intact.

    The file is the single-file JSON form `AnchorSet.save`/`load` emits and `ember ingest
    --anchors PATH` consumes. There is no second serialisation, so the set a client holds is the
    set every consumer of it reads.

    `AnchorSet.load` recomputes `uuid5(_ANCHOR_NS, sha256(label ‖ model_id ‖ embedding))` for
    every record and refuses the file whole when any stated id disagrees. That check is the
    reason this command exists rather than a documented `curl` loop: POST /artifacts has no `id`
    field and `workspace_service` assigns a fresh uuid4, so the documented route silently
    replaces exactly the value that makes two nodes' cells comparable.
    """
    if not path:
        raise SystemExit(
            "--path is required for load. It is the AnchorSet JSON your client wrote with "
            "`AnchorSet.save`, e.g. `--action load --path anchors.json`."
        )
    try:
        aset = AnchorSet.load(path)
    except AnchorSetCorrupt as e:
        # SystemExit, not a traceback: this is an answer about the file, and the operator's next
        # move is to get a good copy of it, not to read Mantle's stack.
        raise SystemExit(f"REFUSED: {e}") from None
    except (OSError, ValueError) as e:
        raise SystemExit(
            f"REFUSED: {path} is not a readable AnchorSet file: {e}. It must be the single-file "
            f"JSON `AnchorSet.save` writes — a `model_id`/`dim` header and an `anchors` list."
        ) from None

    logger.info("AnchorSet in %s: %d anchors, model=%s, dim=%d", path, len(aset), aset.model_id,
                aset.dim)
    logger.info("  fingerprint %s", _fingerprint(aset))
    if dry_run:
        logger.info("[DRY-RUN] verified; nothing written.")
        return

    held = get_live_anchorset(aset.model_id)
    before = len(held) if held is not None else 0

    def _progress(done: int, total: int) -> None:
        logger.info("  ... %d/%d anchors", done, total)

    try:
        anchor_store.save_live_anchorset(aset, progress=_progress)
    except AnchorSetCorrupt as e:
        raise SystemExit(f"REFUSED: {e}") from None
    except anchor_store.TooManySpaces as e:
        raise SystemExit(f"REFUSED: {e}") from None

    loaded = get_live_anchorset(aset.model_id)
    after = len(loaded) if loaded is not None else 0
    logger.info("Loaded: %d anchors in space %s (%d new). Ids preserved from the file.",
                after, aset.model_id, after - before)
    logger.info("This node serves: %s (default %s).", ", ".join(anchor_store.live_spaces()),
                anchor_store.default_space())
    logger.info("Send queries with space_id=%s; a space this node does not serve is refused by "
                "name.", aset.model_id)
    logger.info("Reindex so already-stored artifacts reach the vector cells.")


def action_inspect(_dry_run: bool, space: str = None) -> None:
    spaces = [space] if space else anchor_store.live_spaces()
    if not spaces:
        _inspect_one(None)
    for sp in spaces:
        _inspect_one(sp)


def _inspect_one(space) -> None:
    aset = get_live_anchorset(space)
    if aset is None and space:
        logger.info("This node serves no AnchorSet in space %s. It serves: %s.", space,
                    ", ".join(anchor_store.live_spaces()) or "none")
        return
    if aset is None:
        # The answer an operator came here for, so it states the consequence rather than only
        # the fact: "no AnchorSet" alone reads as inventory, and the thing worth knowing is
        # that recall on this node is lexical and will stay lexical.
        logger.info("No live AnchorSet on this node. The semantic arm is OFF: writes index "
                    "lexically only, and POST /artifacts/recall answers lexically only.")
        logger.info("It is seeded, not generated here — no command in Mantle mints anchors, "
                    "and no later boot will produce one.")
        logger.info("TO FIX: `--action load --path anchors.json` with the set your client "
                    "wrote, then reindex. That route preserves the anchor ids, which are the "
                    "cluster ids; POST /artifacts assigns a fresh uuid4 and cannot.")
        return
    default = " (the default space)" if aset.model_id == anchor_store.default_space() else ""
    logger.info("Live AnchorSet: %d anchors, model=%s, dim=%d%s", len(aset), aset.model_id,
                aset.dim, default)
    logger.info("  queries must arrive with space_id=%s and dim=%d", aset.model_id, aset.dim)
    # The fingerprint is the whole reason two operators can compare nodes at all: it is a hash
    # over the anchor ids, so it says "same coordinate system" or "not" without either node
    # exporting an anchor, a label or a vector.
    fp = _fingerprint(aset)
    logger.info("  fingerprint %s", fp)
    from mantle.search.anchors import indexed_geometry
    rec = indexed_geometry(aset.model_id if aset.model_id != anchor_store._first_space else None)
    if not rec:
        logger.info("  cells: no indexing geometry recorded — nothing has been indexed under any "
                    "AnchorSet on this node yet.")
    elif rec.get("fingerprint") == fp:
        logger.info("  cells: written under this same set.")
    elif rec.get("model_id") != aset.model_id or int(rec.get("dim") or -1) != aset.dim:
        logger.error("  cells: written under %s (model %s, dim %s) — a DIFFERENT SPACE. The "
                     "semantic arm refuses until the sets agree; restore that set or drop the "
                     "cells and reindex.",
                     rec.get("fingerprint"), rec.get("model_id"), rec.get("dim"))
    else:
        logger.warning("  cells: written under %s (%s anchors) — the set has moved within the "
                       "same space since. Existing cells stay readable; REINDEX to cover the "
                       "anchors added since.", rec.get("fingerprint"), rec.get("anchors"))
    logger.info("  (manifold analysis is available via the Beacon add-on)")
    shown = aset.anchors[:_LISTED]
    for a in shown:
        logger.info("  [%s] %s  (%s)", a.tier, a.label, a.anchor_id[:12])
    if len(aset) > len(shown):
        logger.info("  ... and %d more", len(aset) - len(shown))


def action_drop(space: str, dry_run: bool) -> None:
    """Stop serving `space` and delete its cells, in both index segments."""
    if not space:
        raise SystemExit("--space is required for drop: the space_id of the set to drop.")
    aset = get_live_anchorset(space)
    if aset is None:
        raise SystemExit(f"REFUSED: this node serves no space {space!r}; it serves "
                         f"{', '.join(anchor_store.live_spaces()) or 'none'}.")
    if space == anchor_store.default_space():
        raise SystemExit(f"REFUSED: {space!r} is the default space. Set "
                         f"{anchor_store.DEFAULT_SPACE_ENV} to another served space first.")
    clusters = {a.anchor_id for a in aset.anchors}
    if dry_run:
        logger.info("[DRY-RUN] would drop space %s (%d anchors) and delete its cells.", space,
                    len(aset))
        return
    anchor_store.drop_space(space)
    deleted = purge_cells(clusters)
    logger.info("Dropped space %s: its %d anchors no longer route, and %d cells were deleted. "
                "This node serves: %s.", space, len(aset), deleted,
                ", ".join(anchor_store.live_spaces()))


def purge_cells(clusters) -> int:
    """Delete every cell whose cluster is in `clusters`, in every collection and both segments.
    The cells of a dropped space are routed by no anchor, so nothing reads them."""
    from mantle.db.backend import COLLECTION_ARTIFACTS, iter_documents
    from mantle.entities.artifact import Artifact as ArtifactEntity
    from mantle.search.mantle.principal import resolve_cell_principal
    from mantle.search.mantle.wiring import VALID_SEGMENTS, _build_cell_store
    from mantle.services.dependencies import get_store_db

    db_gen = get_store_db()
    db = next(db_gen)
    try:
        collections = set()
        for artifact in iter_documents(db, ArtifactEntity, COLLECTION_ARTIFACTS, {},
                                       unreadable="skip", denied="omit"):
            collections.add(artifact.collection_id or artifact.id)
        owners = {}
        for cid in collections:
            if cid:
                principal = resolve_cell_principal(db, cid)
                if principal:
                    owners[cid] = principal
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass
    deleted = 0
    for segment in VALID_SEGMENTS:
        cells = _build_cell_store(segment)
        if cells is None:
            continue
        for cid, principal in owners.items():
            for cluster in cells.list_clusters(principal, cid):
                if cluster in clusters:
                    cells.delete(principal, cid, cluster)
                    deleted += 1
    return deleted


def main() -> None:
    # `--help` is where an operator meets this tool, and the module docstring is the only place
    # that says what an AnchorSet is for and what is dark without one. Handing it to argparse
    # verbatim means the two cannot drift apart, and it means the person who typed `--help`
    # because recall was returning lexical results reads the answer here.
    parser = argparse.ArgumentParser(
        prog="python -m mantle.system.manage_anchors",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--action", choices=["load", "replace", "inspect", "drop"], required=True,
        help=(
            "load: admit an AnchorSet file (--path), ids preserved and verified. "
            "inspect: whether this node has a live AnchorSet at all — the semantic arm is off "
            "when it does not. Neither MINTS anchors; nothing in Mantle does."
        ),
    )
    parser.add_argument("--path", help="AnchorSet JSON to admit (load).")
    parser.add_argument("--space", help="The space_id to inspect or drop.")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="load: verify the file and report it without writing anything.",
    )
    args = parser.parse_args()
    # CLI: no request context. Anchor admission writes anchor artifacts through the
    # ordinary artifact path.
    from mantle.services.system_identity import system_acting_context

    with system_acting_context(scope="platform.manage-anchors"):
        if args.action == "replace":
            action_replace(args.path, args.dry_run)
        elif args.action == "load":
            action_load(args.path, args.dry_run)
        elif args.action == "inspect":
            action_inspect(args.dry_run, args.space)
        elif args.action == "drop":
            action_drop(args.space, args.dry_run)


if __name__ == "__main__":
    main()
