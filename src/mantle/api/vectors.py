"""Supplied vectors — the ingress of the semantic arm, on both sides.

Mantle never embeds. It receives vectors that someone else already produced, which is
why the request carries a ``space_id`` alongside the numbers: two vectors are only
comparable when they live in the same space, and Mantle has no way to infer which
space a bare list of floats came from. There is one space per node — the one the seeded
AnchorSet names — and nothing here bridges two, so the name is the load-bearing part of
the payload: a vector without one is unusable, and that is why ``space_id`` is required
whenever ``vector`` is present.

Two directions, one contract. A WRITER supplies the vector of the text it is storing
(``POST /artifacts``); a READER supplies the vector it wants ranked against
(``POST /artifacts/recall``). Both are numbers computed elsewhere, so both are
validated here by :func:`validate_vector` and both fail the same way. They part company
only after validation: a stored vector keeps the writer's own space name as its
provenance, while a query vector has to be expressed in the coordinate system the
routing actually uses — see :func:`project_to_anchor_space`.

**Shape is validated; quality never is.** The checks below answer "can this be placed
at all" — finite numbers, a positive dimension, a non-zero norm, and (when an
AnchorSet is live) the dimension the anchors are expressed in. They do not answer
"is this a good vector", which is a question about someone else's model and none of
Mantle's business.

Normalization is not required of the caller: :func:`search.anchors.anchorset.l2norm`
unit-normalizes on the routing path, so any positive-norm vector routes identically
whether or not the writer normalized it. A zero vector is the one exception — it has
no direction, so no nearest anchor exists for it, and it is refused here rather than
failing inside the indexer where the writer would never see it.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from pydantic import BaseModel, Field

#: Upper bound on an accepted dimension. Not a tuning knob — a bound on how much
#: an unauthenticated-shaped payload can make this process allocate before the
#: light cone has said anything. Every embedding space in practical use is far
#: under it.
MAX_VECTOR_DIM = 16384

#: The most passages one write may carry, each a vector and a chunk in the index: a cap on what
#: one request makes this process hold and the index write, as MAX_VECTOR_DIM is per vector.
MAX_PASSAGES = 4096


class VectorIngressError(ValueError):
    """A supplied vector cannot be placed. Routers surface this as a 4xx."""


class SuppliedPassage(BaseModel):
    """One passage of a write's content and the writer's vector for it."""

    start: int = Field(..., ge=0, description="The passage's first character in the content.")
    end: int = Field(..., gt=0, description="One past the passage's last character.")
    values: List[float] = Field(..., description="The passage's vector, in space order.")


class SuppliedVector(BaseModel):
    """A writer's vectors for one write, and the space they belong to: one for the whole
    artifact (``values``), or one per passage of its content (``passages``)."""

    values: List[float] = Field(default_factory=list,
                                description="The vector's components, in space order.")
    passages: List[SuppliedPassage] = Field(
        default_factory=list,
        description="One vector per passage of the content, each with its offsets; each is "
                    "indexed as a chunk of its own, so recall can match the passage, not the "
                    "whole artifact.")
    space_id: str = Field(
        ...,
        description=(
            "Name of the embedding space these components live in. Required: it is what "
            "makes two vectors comparable. On a query it must equal the seeded AnchorSet's "
            "model_id — that is the one space this node ranks in."
        ),
    )


def validate_vector(values: Sequence[float], space_id: Optional[str]) -> SuppliedVector:
    """Return the validated vector, or raise :class:`VectorIngressError`.

    Shape only. The AnchorSet dimension is consulted when one is live, because a
    vector of the wrong width cannot be routed and there is no unrouted path — so
    the writer should learn that at the write, not from a background index job.
    When no AnchorSet is provisioned the dimension is accepted as-is; the vector arm
    already reports that deployment state on its own.

    That acceptance is the writer's, not the reader's. A stored vector on an unseeded node is
    provenance for data at rest and is placed when a set arrives, so accepting it costs the
    writer nothing; a QUERY vector on the same node can never be placed, and
    :func:`project_to_anchor_space` refuses it there rather than answering by recency.
    """
    if not space_id or not space_id.strip():
        raise VectorIngressError(
            "space_id is required when a vector is supplied — without it Mantle cannot "
            "tell whether this vector is comparable to any other"
        )

    dim = len(values)
    if dim == 0:
        raise VectorIngressError("vector must have at least one component")
    if dim > MAX_VECTOR_DIM:
        raise VectorIngressError(f"vector dimension {dim} exceeds the maximum of {MAX_VECTOR_DIM}")

    total = 0.0
    for i, raw in enumerate(values):
        try:
            component = float(raw)
        except (TypeError, ValueError):
            raise VectorIngressError(f"vector component {i} is not a number")
        if not math.isfinite(component):
            raise VectorIngressError(f"vector component {i} is not finite ({raw!r})")
        total += component * component

    if total <= 0.0:
        raise VectorIngressError(
            "vector has zero norm — it names no direction, so no nearest anchor exists for it"
        )

    expected = anchorset_dim(space_id.strip())
    if expected is not None and dim != expected:
        raise VectorIngressError(
            f"vector dimension {dim} does not match this node's anchor geometry ({expected}). "
            "The AnchorSet is the one coordinate system, so a vector of another width names no "
            f"point in it. TO FIX: send {expected}-dimensional vectors from the model that "
            "produced the anchors, or seed the AnchorSet that belongs to this width "
            "(`mantle-anchors load anchors.json`)."
        )

    return SuppliedVector(values=[float(v) for v in values], space_id=space_id.strip())


def validate_passages(passages: Sequence, space_id: Optional[str],
                      content_length: Optional[int] = None) -> SuppliedVector:
    """The validated passages, as one :class:`SuppliedVector`, or :class:`VectorIngressError`.

    ``passages`` is a sequence of ``(start, end, values)``. Each vector is held to
    :func:`validate_vector`'s rules; each span must be non-empty and, when ``content_length`` is
    known, lie inside the content. At most :data:`MAX_PASSAGES`, so one write cannot ask for an
    unbounded index."""
    rows = list(passages)
    if not rows:
        raise VectorIngressError("passages is empty: send at least one, or none at all")
    if len(rows) > MAX_PASSAGES:
        raise VectorIngressError(f"{len(rows)} passages exceed the maximum of {MAX_PASSAGES}")
    out, space = [], None
    for i, (start, end, values) in enumerate(rows):
        if not 0 <= int(start) < int(end):
            raise VectorIngressError(f"passage {i} has no span: start {start}, end {end}")
        if content_length is not None and int(end) > content_length:
            raise VectorIngressError(
                f"passage {i} ends at {end}, past the content's {content_length} characters")
        v = validate_vector(values, space_id)
        space = v.space_id
        out.append(SuppliedPassage(start=int(start), end=int(end), values=v.values))
    return SuppliedVector(space_id=space, passages=out)


def project_to_anchor_space(vector: SuppliedVector) -> List[float]:
    """The query vector, confirmed to be in the coordinate system the routed path reads.

    A query is placed by :func:`search.anchors.routing.route_query` against the live
    AnchorSet, and then compared by raw cosine to the vectors inside whichever cells
    that placement opened. Both steps are statements in the AnchorSet's basis, so a
    vector from another basis does not produce a worse answer — it produces a number
    that is not a similarity at all, while looking exactly like one.

    **The client's space IS the anchor space.** The client seeds the AnchorSet, so it owns
    both halves of the match: the file states its ``model_id`` and every query names the same
    one. Mantle projects between no two spaces — a projection needs the SAME texts embedded in
    both, and Mantle has no model with which to produce either half — so a name that does not
    match is refused here, by name, rather than silently ranked into nonsense.

    **NO AnchorSet is refused by the same rule, and it is one rule rather than two.** A space
    name is unusable when this node ranks in a different one, and it is unusable when this node
    ranks in none — the second is the case where EVERY name is unusable, not the case where any
    name will do. Passing the numbers through instead produced a 200 ordered by something the
    caller did not ask for — by query coverage for a text+vector recall, by recency for a
    vector-only one — and indistinguishable from a real answer, because that is the same body a
    query carrying no vector at all comes back as. A caller that supplied a vector could not
    tell that it had been ignored.

    The 400 covers a hybrid query too: a text+vector recall whose vector names a foreign space is
    refused, even though its text half would narrow perfectly well. Refusing a foreign space and
    accepting a nonexistent one would be the same request answered two ways. Dropping the
    ``vector`` field turns any such call into a text query, which works — see
    :meth:`search.mantle.sse.router_accessor.MantleSseSearchAccessor._by_coverage`, whose
    "a 400 would refuse a query that worked" holds precisely there: a caller that sends no
    vector is one that CANNOT embed, and its query really was answered. A caller that sends one
    can, and asked for it to be used.

    :func:`validate_vector` still accepts any width in this state, because it is also the
    WRITER's door: a stored vector is provenance for data at rest and is placed when a set
    arrives, so refusing it would refuse a write that a later seeding makes good.
    """
    try:
        from mantle.search.anchors.store import get_live_anchorset, live_spaces
        aset = get_live_anchorset(vector.space_id)
        served = live_spaces()
        if aset is None and served:
            # This node ranks, in other spaces than the one named.
            aset = get_live_anchorset()
    except ImportError:
        # No vector arm in this install (the lexical-only surface). Nothing here ranks, which
        # is the unseeded answer below by a different route.
        aset, served = None, []
    except Exception as exc:
        # A set that exists and could not be READ is not the same state as no set, and must
        # never be reported as one — `search/anchors/store.py` refuses to collapse
        # `AnchorSetCorrupt` into `None` for exactly this reason. Same door, same refusal to
        # answer with a corpus dump, different sentence.
        raise VectorIngressError(
            f"query vector names space {vector.space_id!r}, and this node's anchor geometry "
            f"could not be read, so the vector cannot be placed: {exc}. This is a fault in "
            f"this node, not in the request — inspect it with "
            f"`mantle-anchors show`."
        ) from exc
    if aset is None or len(aset) == 0:
        raise VectorIngressError(
            f"query vector names space {vector.space_id!r}, and this node has no AnchorSet — it "
            f"ranks in no space at all, so there is nothing for this vector to be placed "
            f"against. Answering anyway would return everything you can read in recency order, "
            f"which is not this query. "
            f"TO FIX: seed the AnchorSet for {vector.space_id!r} "
            f"(`mantle-anchors load anchors.json`) and "
            f"reindex; or send this recall as a text query, without `vector`, which narrows on "
            f"the query's terms and answers most-recently-updated first."
        )

    target = str(aset.model_id)
    if vector.space_id != target:
        names = ", ".join(repr(s) for s in served) or repr(target)
        raise VectorIngressError(
            f"query vector names space {vector.space_id!r}, and this node's AnchorSets are "
            f"expressed in {names}. Mantle ranks by cosine in the anchors' own basis and "
            f"projects between no two spaces, so a vector from another one would score as a "
            f"similarity without being one. "
            f"TO FIX: send this query with a space_id this node serves — embed it with the same "
            f"model that produced those anchors. If {vector.space_id!r} is the space you meant "
            f"to serve, load the AnchorSet that belongs to it "
            f"(`mantle-anchors load anchors.json`) and "
            f"reindex; a node serves up to MANTLE_MAX_SPACES spaces side by side."
        )
    return list(vector.values)


def anchorset_dim(space_id: Optional[str] = None) -> Optional[int]:
    """The dimension of the live AnchorSet in ``space_id`` (the default space when ``None``), or
    ``None`` when this node serves no set in that space.

    Read through the same store the ingest arm reads, so the width accepted here and
    the width routing requires are one number rather than two that agree by habit.
    """
    try:
        from mantle.search.anchors.store import get_live_anchorset
        aset = get_live_anchorset(space_id)
    except Exception:
        return None
    if aset is None or len(aset) == 0:
        return None
    return int(aset.dim)


__all__ = [
    "MAX_VECTOR_DIM",
    "SuppliedVector",
    "VectorIngressError",
    "anchorset_dim",
    "project_to_anchor_space",
    "validate_vector",
]
