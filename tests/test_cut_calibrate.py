import numpy as np
import pytest

from rra_population_urbanicity.cut import calibrate

WIDTH = 8
UC, DUC, SUB, LOW = 30, 23, 21, 12
RULE = calibrate.Rule(
    order=[30, 23, 22, 21, 13, 12, 11],
    minimum={30: 50_000, 23: 5_000, 22: 2_500, 21: 5_000, 13: 500},
    contiguity={30: 4, 23: 4, 22: 4, 21: 8, 13: 8},
    default=[30, 23, 22, 21],
    width=WIDTH,
)


def cells(*rows: tuple[int, int, int, float, float]) -> tuple[np.ndarray, ...]:
    """Cells as (row, column, class, people, ranking), in flat arrays."""
    table = np.array(rows, dtype=np.float64)
    flat = (table[:, 0] * WIDTH + table[:, 1]).astype(np.int64)
    return flat, table[:, 3], table[:, 2].astype(np.uint8), table[:, 4]


def test_components_follow_the_contiguity_and_do_not_wrap() -> None:
    # (0, 7) and (1, 0) are neighbours in flat order but not on the grid.
    flat = np.array([0, 1, 7, 8, 18, 27])
    rook = calibrate.components(flat, WIDTH, 4)
    assert rook[0] == rook[1] == rook[3]
    assert len({rook[0], rook[2], rook[4], rook[5]}) == 4
    queen = calibrate.components(flat, WIDTH, 8)
    assert queen[4] == queen[5]  # (2, 2) and (3, 3) touch at a corner
    assert queen[2] != queen[3]  # (0, 7) and (1, 0) do not
    assert calibrate.components(np.zeros(0, dtype=np.int64), WIDTH, 4).size == 0


def test_urban_centres_are_split_and_small_pieces_dropped() -> None:
    # A city of three cells (90,000 people) and one of two (40,000), ranked
    # alternately, and 60,000 people of low density. The target of 30% needs
    # 57,000 of the cities' people.
    flat, people, code, rank = cells(
        (0, 0, UC, 30_000, 3000),
        (0, 1, UC, 30_000, 2900),
        (0, 2, UC, 30_000, 2800),
        (2, 5, UC, 20_000, 2950),
        (2, 6, UC, 20_000, 2850),
        (4, 0, LOW, 60_000, 100),
    )
    result = calibrate.solve(flat, people, code, rank, 0.3, RULE)
    # Keeping three cells makes the first city's piece of 60,000; the second
    # city's cell is a piece of 20,000, under the minimum, and dropped.
    assert result.urban.tolist() == [True, True, False, False, False, False]
    assert (result.status, result.split_class, result.threshold) == (
        "calibrated",
        UC,
        2900,
    )
    assert (result.pieces_kept, result.pieces_dropped) == (1, 1)
    assert result.people_dropped == 20_000


def test_kept_cells_count_with_the_urban_cells_they_touch() -> None:
    # A city of 100,000; two suburban cells beside it, and a denser one on
    # its own. The target needs 2,000 suburban people.
    flat, people, code, rank = cells(
        (1, 1, UC, 50_000, 5000),
        (1, 2, UC, 50_000, 5000),
        (1, 3, SUB, 1_000, 900),
        (1, 0, SUB, 1_000, 800),
        (3, 6, SUB, 2_000, 950),
        (5, 0, LOW, 50_000, 50),
    )
    result = calibrate.solve(flat, people, code, rank, 102_000 / 154_000, RULE)
    # The suburban cells beside the city are in its piece; the denser cell on
    # its own has 2,000 people, under the urban cluster's 5,000, and is dropped.
    assert result.urban.tolist() == [True, True, True, True, False, False]
    assert result.split_class == SUB
    assert result.threshold == 800


def test_a_class_the_minimum_cannot_split_is_kept_whole() -> None:
    # Only 30,000 people in urban centres, under their minimum, as on the
    # small side of a border; a town of 6,000 in two cells.
    flat, people, code, rank = cells(
        (0, 0, UC, 30_000, 3000),
        (2, 2, DUC, 3_000, 2000),
        (2, 3, DUC, 3_000, 1900),
        (0, 5, LOW, 64_000, 100),
    )
    # Keeping the urban centres whole goes past the target of 20%, to 30%.
    over = calibrate.solve(flat, people, code, rank, 0.2, RULE)
    assert over.urban.tolist() == [True, False, False, False]
    assert (over.status, over.split_class) == ("short", UC)
    # With a target above the urban centres, they are urban and the town is split.
    beyond = calibrate.solve(flat, people, code, rank, 0.33, RULE)
    assert beyond.urban.tolist() == [True, True, True, False]
    assert (beyond.status, beyond.split_class) == ("calibrated", DUC)


def test_the_closer_side_of_the_target_is_kept() -> None:
    # A town of two cells, 4,000 people each: one cell alone is a piece under
    # the minimum of 5,000, so the choice is between 0 and 8,000 people.
    flat, people, code, rank = cells(
        (2, 2, DUC, 4_000, 2000),
        (2, 3, DUC, 4_000, 1900),
        (6, 6, LOW, 92_000, 100),
    )
    # A need of 9,000 is nearer 8,000.
    near = calibrate.solve(flat, people, code, rank, 0.09, RULE)
    assert near.urban.tolist() == [True, True, False]
    # A need of 3,000 is nearer 0: the first cell is kept by the threshold and
    # dropped by the minimum.
    under = calibrate.solve(flat, people, code, rank, 0.03, RULE)
    assert under.urban.tolist() == [False, False, False]
    assert (under.threshold, under.pieces_dropped, under.people_dropped) == (
        2000,
        1,
        4000,
    )


def test_a_class_with_no_minimum_keeps_the_closest_number_of_cells() -> None:
    flat, people, code, rank = cells(
        (0, 0, UC, 60_000, 3000),
        (3, 0, LOW, 500, 400),
        (3, 4, LOW, 1_000, 300),
        (5, 5, LOW, 38_500, 60),
    )
    # 61,000 people: the first low-density cell gets to 60,500, the second
    # to 61,500; 61,000 sits between, and the tie goes to fewer cells.
    result = calibrate.solve(flat, people, code, rank, 0.61, RULE)
    assert result.urban.tolist() == [True, True, False, False]
    assert (result.split_class, result.threshold, result.pieces_kept) == (LOW, 400, 0)
    # A target met by the class above keeps none of the split class.
    exact = calibrate.solve(flat, people, code, rank, 0.6, RULE)
    assert exact.urban.tolist() == [True, False, False, False]
    assert exact.threshold == float("inf")


def test_a_target_met_by_a_class_above_keeps_none_of_the_split_class() -> None:
    flat, people, code, rank = cells(
        (0, 0, UC, 60_000, 3000),
        (0, 1, UC, 0, 0),  # an empty cell of the city
        (3, 0, DUC, 6_000, 400),
        (5, 5, LOW, 34_000, 60),
    )
    result = calibrate.solve(flat, people, code, rank, 0.6, RULE)
    assert result.urban.tolist() == [True, True, False, False]
    assert result.split_class == DUC
    assert result.pieces_kept == 0


@pytest.mark.parametrize(
    ("target", "total", "status", "urban"),
    [
        (np.nan, 1.0, "no_target", [True, False]),
        (0.5, 0.0, "no_people", [False, False]),
        (0.0, 1.0, "none_urban", [False, False]),
        (1.0, 1.0, "all_urban", [True, True]),
    ],
)
def test_countries_with_nothing_to_calibrate(
    target: float, total: float, status: str, urban: list[bool]
) -> None:
    flat, people, code, rank = cells((0, 0, UC, total, 1), (0, 4, LOW, 0, 0))
    result = calibrate.solve(flat, people, code, rank, target, RULE)
    assert result.status == status
    assert result.urban.tolist() == urban


def test_a_target_beyond_the_classified_people_is_short() -> None:
    # Most people are in a cell with no class, so no walk reaches 90%.
    flat, people, code, rank = cells((0, 0, UC, 60_000, 3000), (2, 2, 255, 40_000, 0))
    result = calibrate.solve(flat, people, code, rank, 0.9, RULE)
    assert result.status == "unreachable"
    assert result.urban.tolist() == [True, False]
