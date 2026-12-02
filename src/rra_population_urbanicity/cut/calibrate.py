"""The calibrated cut for one country: which of its cells are urban.

The country's cells are given as flat indices on a grid window, each with the
country's people in it, the cell's class and its ranking. Walking the classes
from most to least urban, each class is urban whole until the class in which
the country's target falls, the split class. Its cells are ranked, and kept
from the top. Kept cells form pieces together with the urban cells of the
classes above, by the split class's contiguity, and kept cells in a piece with
fewer of the country's people than the split class's minimum are dropped. The
number of cells kept is solved for the share closest to the target.

As cells are added in rank order, pieces only grow and merge, so a piece that
once has enough people always has: the people kept never fall as more cells
are added, which makes a binary search exact.

If the minimum leaves the country short of its target even with every cell of
the split class kept, the split class is made urban whole. The target falls
within the split class, so that always meets it, and goes past it.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csgraph

type IntArray = npt.NDArray[np.int64]
type FloatArray = npt.NDArray[np.float64]
type BoolArray = npt.NDArray[np.bool_]

# Offsets to the neighbours that follow a cell, by contiguity: (rows, columns).
NEIGHBOURS = {4: [(0, 1), (1, 0)], 8: [(0, 1), (1, 0), (1, 1), (1, -1)]}
# How close a share must come to 0 or 1 to count as all or nothing.
EDGE = 1e-9


@dataclass(frozen=True)
class Rule:
    """How a country's cells are cut, beyond its target."""

    # Class codes from most to least urban.
    order: list[int]
    # The fewest people a piece needs, by the class being split; 0 for none.
    minimum: dict[int, float]
    # The contiguity of pieces, by the class being split.
    contiguity: dict[int, int]
    # The classes the default cut counts as urban, for a country with no target.
    default: list[int]
    # The width of the grid window the cells' flat indices are on.
    width: int


@dataclass
class Solution:
    """The cut of one country."""

    urban: BoolArray
    status: str
    split_class: int | None = None
    threshold: float | None = None
    pieces_kept: int = 0
    pieces_dropped: int = 0
    people_dropped: float = 0.0


def components(flat: IntArray, width: int, contiguity: int) -> IntArray:
    """A label for each cell of a set, the same for cells joined by contiguity."""
    if flat.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(flat, kind="stable")
    ordered = flat[order]
    col = ordered % width
    first, second = [], []
    for d_row, d_col in NEIGHBOURS[contiguity]:
        target = ordered + d_row * width + d_col
        position = np.minimum(np.searchsorted(ordered, target), ordered.size - 1)
        found = ordered[position] == target
        if d_col == 1:
            found &= col < width - 1
        elif d_col == -1:
            found &= col > 0
        first.append(np.flatnonzero(found))
        second.append(position[found])
    rows, cols = np.concatenate(first), np.concatenate(second)
    graph = sparse.coo_matrix(
        (np.ones(rows.size, dtype=np.int8), (rows, cols)),
        shape=(ordered.size, ordered.size),
    )
    _, labels = csgraph.connected_components(graph, directed=False)
    result = np.empty(flat.size, dtype=np.int64)
    result[order] = labels
    return result


@dataclass
class _Split:
    """The split class's candidates, ranked, against the urban body above them."""

    flat: IntArray
    people: FloatArray
    body: IntArray
    candidates: IntArray
    minimum: float
    contiguity: int
    width: int

    def kept(self, n: int) -> tuple[float, BoolArray, IntArray, BoolArray]:
        """With the top `n` candidates: the people kept, which are kept, and pieces."""
        chosen = self.candidates[:n]
        members = np.concatenate([self.body, chosen])
        labels = components(self.flat[members], self.width, self.contiguity)
        piece_people = np.bincount(labels, weights=self.people[members])
        valid = piece_people >= self.minimum
        ok = valid[labels[self.body.size :]]
        return float(self.people[chosen][ok].sum()), ok, labels[self.body.size :], valid


def split(
    flat: IntArray,
    people: FloatArray,
    rank: FloatArray,
    body: BoolArray,
    candidates: BoolArray,
    need: float,
    minimum: float,
    contiguity: int,
    width: int,
) -> tuple[BoolArray, float, int, int, float] | None:
    """Keep the split class's cells, from the top of the ranking, to meet `need`.

    Returns the cells kept, the threshold (the last kept cell's ranking), the
    pieces kept and dropped, and the people dropped; or None if even every
    candidate cannot meet `need` under the minimum.
    """
    ranked = np.flatnonzero(candidates)
    ranked = ranked[np.argsort(-rank[ranked], kind="stable")]
    kept = np.zeros(flat.size, dtype=bool)
    if minimum <= 0:
        # The share after keeping 0, 1, ... cells; the count closest to the need.
        totals = np.concatenate([[0.0], np.cumsum(people[ranked])])
        n = int(np.argmin(np.abs(totals - need)))
        kept[ranked[:n]] = True
        threshold = float(rank[ranked[n - 1]]) if n else float("inf")
        return kept, threshold, 0, 0, 0.0
    state = _Split(
        flat, people, np.flatnonzero(body), ranked, minimum, contiguity, width
    )
    if state.kept(ranked.size)[0] < need:
        return None
    low, high = 0, ranked.size  # kept(low) < need <= kept(high), or low = 0
    if state.kept(0)[0] >= need:
        high = 0
    while high - low > 1:
        middle = (low + high) // 2
        if state.kept(middle)[0] >= need:
            high = middle
        else:
            low = middle
    n = high
    if n > 0 and need - state.kept(n - 1)[0] < state.kept(n)[0] - need:
        n -= 1
    _, ok, labels, valid = state.kept(n)
    kept[ranked[:n][ok]] = True
    with_candidates = np.unique(labels)
    dropped_people = float(people[ranked[:n]][~ok].sum())
    threshold = float(rank[ranked[n - 1]]) if n else float("inf")
    pieces_kept = int(valid[with_candidates].sum())
    return (
        kept,
        threshold,
        pieces_kept,
        with_candidates.size - pieces_kept,
        dropped_people,
    )


def uncalibrated(
    code: npt.NDArray[np.uint8], total: float, target: float, rule: Rule
) -> Solution | None:
    """The cut of a country with nothing to calibrate, or None."""
    if np.isnan(target):
        return Solution(np.isin(code, rule.default), "no_target")
    if total <= 0:
        return Solution(np.zeros(code.size, dtype=bool), "no_people")
    if target <= EDGE:
        return Solution(np.zeros(code.size, dtype=bool), "none_urban")
    if target >= 1 - EDGE:
        return Solution(np.ones(code.size, dtype=bool), "all_urban")
    return None


def solve(
    flat: IntArray,
    people: FloatArray,
    code: npt.NDArray[np.uint8],
    rank: FloatArray,
    target: float,
    rule: Rule,
) -> Solution:
    """Which of a country's cells are urban, for its target share."""
    total = float(people.sum())
    if (settled := uncalibrated(code, total, target, rule)) is not None:
        return settled
    need_total = target * total
    urban = np.zeros(flat.size, dtype=bool)
    for k in rule.order:
        in_k = code == k
        above = float(people[urban].sum())
        if above + float(people[in_k].sum()) <= need_total:
            urban |= in_k
            continue
        result = split(
            flat,
            people,
            rank,
            urban,
            in_k,
            need_total - above,
            rule.minimum.get(k, 0.0),
            rule.contiguity.get(k, 4),
            rule.width,
        )
        if result is None:
            return Solution(urban | in_k, "short", split_class=k)
        kept, threshold, pieces_kept, pieces_dropped, people_dropped = result
        return Solution(
            urban | kept,
            "calibrated",
            split_class=k,
            threshold=threshold,
            pieces_kept=pieces_kept,
            pieces_dropped=pieces_dropped,
            people_dropped=people_dropped,
        )
    # Every class is urban and the target is still not met: the rest of the
    # people are in cells with no class.
    return Solution(urban, "unreachable")
