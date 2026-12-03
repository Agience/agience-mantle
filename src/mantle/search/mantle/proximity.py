"""What is near a query: the probe the vector arm scores a cell with.

The engine asks one question of a decrypted cell: how far is each authorized row from the query.
The host's instrument answers it with `SpectrumProbe`, an exact range probe over plain L2. Mantle
does not import the instrument, so the probe reaches it through the host's ``optics`` seam: a host that
registers that seam with `prism.runner` (``ember`` does, at import) hands over
``optics.proximity_probe_factory()``, and this module returns it.

A node with no host in its process has no instrument to call. It gets :class:`FullScan`, which
keeps `SpectrumProbe`'s contract (``within(query, radius)`` returns every row within ``radius``,
sorted by ``(distance, index)``) by measuring every row. Either way the engine runs one path.

The radius covers the whole gallery, because recall has no count and no threshold: the cut
decides what belongs, so the probe returns every row. :func:`covering_radius` derives that
radius from the rows themselves and the rounding law, so no row is dropped by a distance that
rounds past a hand-picked bound.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List

import numpy as np

ProbeFactory = Callable[[np.ndarray], object]


@dataclass(frozen=True)
class Hit:
    """One row of the gallery and its L2 distance from the query."""
    index: int
    distance: float


class FullScan:
    """`SpectrumProbe`'s ``within`` contract, measured over every row."""

    def __init__(self, spectra) -> None:
        self._gallery = np.asarray(spectra, dtype=np.float64)

    def __len__(self) -> int:
        return len(self._gallery)

    def within(self, query, radius: float) -> List[Hit]:
        if not len(self._gallery):
            return []
        q = np.asarray(query, dtype=np.float64).ravel()
        dist = np.linalg.norm(self._gallery - q, axis=1)
        keep = np.nonzero(dist <= radius)[0]
        order = keep[np.lexsort((keep, dist[keep]))]
        return [Hit(index=int(i), distance=float(dist[i])) for i in order]


def _registered_factory():
    """``optics.proximity_probe_factory()`` from the host's seam, or ``None`` when no host
    registered one."""
    from mantle.search import ranking

    try:
        optics = ranking._registered_seam("optics")  # noqa: SLF001 — the declared resolver
    except Exception:  # noqa: BLE001 — a host that cannot import serves the full scan
        return None
    make = getattr(optics, "proximity_probe_factory", None) if optics is not None else None
    return make() if make is not None else None


def probe_factory() -> ProbeFactory:
    """The probe a cell is scored with: the host's instrument when it provides one, else the full scan."""
    return _registered_factory() or FullScan


def covering_radius(rows: np.ndarray, query: np.ndarray) -> float:
    """A radius that holds every row of ``rows`` about ``query``.

    By the triangle inequality no row lies further than ``max ||row|| + ||query||``. The
    distance a probe computes rounds, so the bound is widened by the rounding law over the
    operations behind it: a subtraction, a square and an addition per component for the
    distance, and a square and an addition per component for each of the two norms.
    """
    from prism.rounding import accumulated_rounding

    g = np.asarray(rows, dtype=np.float64)
    q = np.asarray(query, dtype=np.float64).ravel()
    reach = float(np.linalg.norm(g, axis=1).max()) + float(np.linalg.norm(q))
    total = reach * reach
    dim = q.size
    band = accumulated_rounding(3 * dim + 4 * dim, total, float(np.finfo(np.float64).eps))
    return math.nextafter(math.sqrt(total + band), math.inf)


__all__ = ["FullScan", "Hit", "covering_radius", "probe_factory"]
