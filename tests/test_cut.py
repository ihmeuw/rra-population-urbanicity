from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from click.testing import CliRunner

from rra_population_urbanicity import admin
from rra_population_urbanicity import constants as puc
from rra_population_urbanicity.classifiers.degurba import scheme
from rra_population_urbanicity.classify import runner as classify_runner
from rra_population_urbanicity.cli import purun
from rra_population_urbanicity.cut import calibrate, cuts
from rra_population_urbanicity.cut import runner as cut_runner
from rra_population_urbanicity.cut.specification import (
    CalibratedCut,
    FixedCut,
    read_cut,
    write_cut,
)
from rra_population_urbanicity.data import UrbanicityData
from rra_population_urbanicity.grid import GRIDS
from rra_population_urbanicity.specification import ClassificationSpecification
from rra_population_urbanicity.tabulate import deliverable
from tests.conftest import TINY, ghsl_spec, write_raster
from tests.test_tabulate import spec

TP = "2025q1"
# The functions the world below replaces, kept to test on their own.
TARGETS = cut_runner.targets
COUNTRY_RASTER = cut_runner.country_raster
AAA, BBB, CCC = 100, 200, 300
UC, DUC, LOW, VERY_LOW = 30, 23, 12, 11
CUT = CalibratedCut(
    name="national",
    kind="calibrated",
    target="wup2025_national_definitions",
    countries="raking_gbd_2023",
    neighbourhood=3,
    minimum={
        "urban_centre": 50_000,
        "dense_urban_cluster": 5_000,
        "semi_dense_urban_cluster": 2_500,
        "suburban": 5_000,
        "rural_cluster": 500,
    },
)
# AAA's city: its cells' people and ranking, by (row, column).
CITY_RANKS = {
    (2, 2): 2900,
    (2, 3): 2950,
    (2, 4): 2800,
    (3, 2): 2850,
    (3, 3): 3000,
    (3, 4): 2700,
    (4, 2): 2600,
    (4, 3): 2750,
    (4, 4): 2500,
}


class FakeShapes:
    """A set of units: their ISO3 codes, and which are countries."""

    def __init__(self, iso3: dict[int, str], countries: list[int]) -> None:
        self._iso3 = iso3
        self._countries = countries

    def ihme_loc_ids(self) -> pd.Series:
        return pd.Series(self._iso3)

    def country_ids(self) -> list[int]:
        return self._countries


# Two of the raking set's places share the placeholder code ZZZ.
RAKING = FakeShapes(
    {AAA: "AAA", BBB: "BBB", CCC: "CCC", 401: "ZZZ", 402: "ZZZ"},
    [AAA, BBB, CCC, 401, 402],
)
LSAE = FakeShapes({1: "AAA", 2: "BBB", 3: "CCC", 4: "XKX", 5: "ZZZ"}, [1, 2, 3, 4, 5])
PARENTS = {
    id(RAKING): {11: AAA, 21: BBB, 31: CCC},
    id(LSAE): {1011: 1, 2021: 2, 3031: 3, 4041: 4, 5051: 5},
}


def unit_parents(shapes: Any) -> pd.DataFrame:
    parents = PARENTS[id(shapes)]
    return pd.DataFrame(
        {
            "location_id": list(parents),
            "country_id": list(parents.values()),
            "admin1_id": list(parents),
        }
    )


def world_cells() -> list[tuple[int, int, int, int, float]]:
    """Cells as (row, column, class, raking unit, people).

    AAA has a city of 90,000 people in a 3 x 3 block, a lone urban-centre
    cell of 20,000 and 30,000 people of low density. BBB has a town of
    8,000 and 12,000 people of low density. Both have 1,000 people in the
    cell (11, 5) on their border. CCC, with no target, has one cell of 500.
    """
    rows = [(r, c, UC, 11, 10_000.0) for (r, c) in CITY_RANKS]
    rows.append((8, 1, UC, 11, 20_000.0))
    rows += [(10, c, LOW, 11, 5_000.0) for c in range(6)]
    rows += [(r, c, DUC, 21, 2_000.0) for r in (6, 7) for c in (8, 9)]
    rows += [(11, c, LOW, 21, 2_000.0) for c in range(6, 12)]
    rows += [(11, 5, LOW, 11, 1_000.0), (11, 5, LOW, 21, 1_000.0)]
    rows.append((0, 10, UC, 31, 500.0))
    return rows


@pytest.fixture
def cut_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[UrbanicityData, str]:
    monkeypatch.setitem(GRIDS, TINY.name, TINY)
    monkeypatch.setitem(admin.SHAPES, cut_runner.COUNTRIES, RAKING)
    monkeypatch.setitem(admin.SHAPES, cut_runner.LSAE, LSAE)
    monkeypatch.setattr(admin, "unit_parents", unit_parents)
    data = UrbanicityData(tmp_path / "output")
    version = classify_runner.reserve_version(data.classifications_root)
    root = data.classification_root(version)
    classification = spec().model_copy(update={"time_points": [TP]})
    classification.to_yaml(root / "specification.yaml")
    scheme.DEGURBA_L2.to_yaml(root / "scheme.yaml")

    codes = np.full(TINY.shape, VERY_LOW, dtype=np.uint8)
    codes[0, 0] = scheme.NODATA
    codes[4, 5] = UC  # an empty cell of AAA's city
    for r, c, code, _, _ in world_cells():
        codes[r, c] = code
    write_raster(data.class_raster_path(version, TP), codes, scheme.NODATA)

    table = pd.DataFrame(world_cells(), columns=["row", "col", "code", "unit", "pop"])
    for shapes, units in [
        (cut_runner.COUNTRIES, {11: 11, 21: 21, 31: 31}),
        (cut_runner.LSAE, {11: 1011, 21: 2021, 31: 4041}),
    ]:
        path = (
            data.population_by_admin_root(TINY.name, classification.population, shapes)
            / f"{TP}.parquet"
        )
        path.parent.mkdir(parents=True)
        pd.DataFrame(
            {
                "row": table["row"],
                "col": table["col"],
                "location_id": table["unit"].map(units),
                "population": table["pop"],
            }
        ).to_parquet(path)

    rank = np.zeros(TINY.shape)
    for (r, c), value in CITY_RANKS.items():
        rank[r, c] = value
    rank[8, 1] = 3100
    countries = np.full(TINY.shape, AAA, dtype=np.int32)
    countries[:, 6:] = BBB
    countries[0, 9:] = CCC
    monkeypatch.setattr(cut_runner, "ranking", lambda *args: rank)
    monkeypatch.setattr(cut_runner, "country_raster", lambda grid: countries)
    monkeypatch.setattr(
        cut_runner,
        "targets",
        lambda data, year: pd.Series({AAA: 70 / 141, BBB: 8 / 21, CCC: np.nan}),
    )
    return data, version


def test_each_country_meets_its_target(
    cut_world: tuple[UrbanicityData, str], tmp_path: Path
) -> None:
    data, version = cut_world
    path = tmp_path / "national.yaml"
    write_cut(CUT, path)
    result = CliRunner().invoke(
        purun, ["cut", "run", version, str(path), "-o", str(data.root)]
    )
    assert result.exit_code == 0, result.output
    assert result.output.startswith(f"{TP}: {{'calibrated': 2, 'no_target': 1}}")

    out_dir = cuts.cut_root(data, version, "national")
    table = pd.read_parquet(out_dir / f"countries_{TP}.parquet").set_index("iso3")
    # AAA keeps 7 of its city's cells, 70,000 people, at a threshold of 2,700;
    # the lone cell of 20,000 is a piece under the minimum and is dropped.
    aaa = table.loc["AAA"]
    assert (aaa["status"], aaa["split_class"], aaa["threshold"]) == (
        "calibrated",
        UC,
        2700,
    )
    assert (aaa["pieces_kept"], aaa["pieces_dropped"]) == (1, 1)
    assert aaa["people_dropped"] == 20_000
    assert aaa["urban_share"] == pytest.approx(70 / 141)
    # BBB's target is met by its town, so none of its low density is kept.
    bbb = table.loc["BBB"]
    assert (bbb["split_class"], bbb["urban_share"]) == (LOW, pytest.approx(8 / 21))
    assert table.loc["CCC", "status"] == "no_target"

    with rasterio.open(out_dir / f"urban_{TP}.tif") as src:
        urban = src.read(1)
    kept = {(r, c) for (r, c), rank in CITY_RANKS.items() if rank >= 2700}
    for r, c in CITY_RANKS:
        assert urban[r, c] == ((r, c) in kept)
    assert urban[8, 1] == 0
    assert urban[6:8, 8:10].all()
    assert urban[0, 10] == 1  # CCC's default cut
    assert urban[0, 0] == cut_runner.NODATA
    assert urban[4, 5] == 0  # the empty city cell is AAA's split class, not kept

    border = pd.read_parquet(out_dir / f"border_cells_{TP}.parquet")
    assert border[["row", "col"]].drop_duplicates().to_numpy().tolist() == [[11, 5]]
    assert not border["urban"].any()

    raking = pd.read_parquet(
        out_dir / "tabulations" / cut_runner.COUNTRIES / f"{TP}.parquet"
    )
    by_unit = raking.set_index("location_id")
    assert by_unit.loc[11].tolist() == [141_000, 70_000, 71_000]
    assert by_unit.loc[21].tolist() == [21_000, 8_000, 13_000]
    lsae = pd.read_parquet(out_dir / "tabulations" / cut_runner.LSAE / f"{TP}.parquet")
    # CCC's cell is LSAE's unit in XKX, a country the raking set does not
    # have; it takes the cell's category.
    assert lsae.set_index("location_id").loc[4041].tolist() == [500, 500, 0]

    manifest = yaml.safe_load((out_dir / "manifest.yaml").read_text())
    entry = manifest["time_points"][TP]
    assert entry["people_dropped"] == 20_000
    assert entry["gap_points"]["median"] == pytest.approx(0.0, abs=1e-9)
    assert entry["tabulations"][cut_runner.LSAE]["people"] == 162_500

    # The consumers read the cut by its name.
    people = cuts.by_unit(data, version, "national", cut_runner.COUNTRIES, TP)
    assert people.set_index("location_id").loc[31].tolist() == [500, 500, 0]
    assert read_cut(out_dir / "specification.yaml").classification == version


def test_a_cut_is_not_replaced_by_a_different_one(
    cut_world: tuple[UrbanicityData, str],
) -> None:
    data, version = cut_world
    cut_runner.run(data, version, CUT, [TP])
    again = cut_runner.run(data, version, CUT, [TP])
    assert list(again["time_points"]) == [TP]
    changed = CUT.model_copy(update={"neighbourhood": 5})
    with pytest.raises(ValueError, match="already has a different cut named national"):
        cut_runner.run(data, version, changed, None)


def test_a_fixed_cut_follows_the_class_tabulation(
    cut_world: tuple[UrbanicityData, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data, version = cut_world
    tabulation = data.classification_root(version) / "tabulations" / cut_runner.LSAE
    tabulation.mkdir(parents=True)
    pd.DataFrame(
        {
            "location_id": [1011, 1011, 1011, 2021, 0],
            "class_code": [UC, LOW, scheme.NODATA, DUC, LOW],
            "population": [90.0, 30.0, 5.0, 8.0, 1.0],
        }
    ).to_parquet(tabulation / f"{TP}.parquet")
    cities = FixedCut(name="cities_only", kind="fixed", urban=["urban_centre"])
    manifest = cut_runner.run(data, version, cities, None)
    assert manifest["time_points"] == {}
    people = cuts.by_unit(data, version, "cities_only", cut_runner.LSAE, TP)
    assert people.set_index("location_id").loc[1011].tolist() == [125, 90, 30]
    default = cuts.by_unit(data, version, cuts.DEFAULT, cut_runner.LSAE, TP)
    assert default.set_index("location_id").loc[2021].tolist() == [8, 8, 0]
    assert cuts.output_root(data, version, cuts.DEFAULT) == data.classification_root(
        version
    )

    # The deliverable under a cut is written in the cut's directory.
    monkeypatch.setattr(
        deliverable,
        "units",
        lambda shapes: pd.DataFrame(
            {
                "location_id": [1011, 2021],
                "ihme_loc_id": ["A", "B"],
                "location_name": ["a", "b"],
            }
        ),
    )
    rates = data.root / "rates.csv"
    pd.DataFrame({"location_id": [1011]}).to_csv(rates, index=False)
    monkeypatch.setattr(puc, "RT_RATES_PATH", rates)
    path = deliverable.run(data, version, "cities_only")
    assert path.parent == cuts.cut_root(data, version, "cities_only") / "deliverables"
    written = pd.read_csv(path).set_index("location_id")
    assert written.loc[1011, "urban_share"] == pytest.approx(90 / 125)
    assert written.loc[1011, "has_rt_rates"]


def test_cuts_are_checked_against_the_classification(
    cut_world: tuple[UrbanicityData, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data, version = cut_world
    with pytest.raises(FileNotFoundError, match="has no cut named elsewhere"):
        cuts.read(data, version, "elsewhere")
    wrong = FixedCut(name="towns", kind="fixed", urban=["town"])
    with pytest.raises(ValueError, match="has no classes \\['town'\\]"):
        cut_runner.run(data, version, wrong, None)
    path = data.classification_root(version) / "scheme.yaml"
    scheme.DEGURBA_L2.model_copy(update={"ordered": False}).to_yaml(path)
    with pytest.raises(ValueError, match="not ordered, so it cannot be calibrated"):
        cut_runner.run(data, version, CUT, None)


def test_the_ranking_is_people_over_land_in_the_square(ghsl_world: Path) -> None:
    # The town: 2,000 people per km² in rows and columns 2-6, and a river in
    # column 9 with no land.
    data = UrbanicityData(ghsl_world)
    classification = ClassificationSpecification.model_validate(ghsl_spec())
    rank = cut_runner.ranking(data, classification, "2020q1", 3, TINY.full_window)
    assert rank[4, 4] == pytest.approx(2000)
    assert rank[2, 2] == pytest.approx(4 * 2000 / 9)
    # Beside the river the square has six cells of land and nobody in them.
    assert rank[4, 9] == 0


def test_targets_and_lsae_countries_come_by_iso3(
    cut_world: tuple[UrbanicityData, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data, _ = cut_world
    monkeypatch.setattr(
        cut_runner,
        "wup_tables",
        lambda data, year: (None, pd.Series({"AAA": 0.5, "BBB": 0.25, "ZZZ": 1.0})),
    )
    target = TARGETS(data, 2025)
    assert target[AAA] == 0.5
    assert target[BBB] == 0.25
    assert np.isnan(target[CCC])
    countries = cut_runner.lsae_countries()
    assert countries[1011] == AAA
    assert countries[3031] == CCC
    assert np.isnan(countries[4041])  # XKX is in Serbia in the raking set
    assert np.isnan(countries[5051])  # ZZZ names no one place


def test_the_country_raster_is_the_raking_units_nearest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []

    def nearest(grid: Any, shapes: Any) -> int:
        calls.append(shapes)
        return 7

    monkeypatch.setattr(admin, "nearest_country_raster", nearest)
    monkeypatch.setitem(admin.SHAPES, cut_runner.COUNTRIES, RAKING)
    assert COUNTRY_RASTER(TINY) == 7
    assert calls == [RAKING]


@pytest.mark.parametrize(
    ("status", "split_class", "whole"),
    [
        ("no_target", None, [30, 23, 22, 21]),
        ("all_urban", None, [30, 23, 22, 21, 13, 12, 11]),
        ("unreachable", None, [30, 23, 22, 21, 13, 12, 11]),
        ("none_urban", None, []),
        ("calibrated", 22, [30, 23]),
        ("short", 22, [30, 23, 22]),
    ],
)
def test_the_classes_a_country_makes_urban_whole(
    status: str, split_class: int | None, whole: list[int]
) -> None:
    rule = calibrate.Rule(
        order=[30, 23, 22, 21, 13, 12, 11],
        minimum={},
        contiguity={},
        default=[30, 23, 22, 21],
        width=1,
    )
    solution = calibrate.Solution(
        np.zeros(0, dtype=bool), status, split_class=split_class
    )
    assert cut_runner.whole_classes(solution, rule) == whole


def test_a_tabulation_that_loses_people_is_refused(
    cut_world: tuple[UrbanicityData, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data, version = cut_world
    real = cut_runner.tabulate

    def lossy(*args: Any) -> pd.DataFrame:
        table = real(*args)
        return table.iloc[1:]

    monkeypatch.setattr(cut_runner, "tabulate", lossy)
    with pytest.raises(ValueError, match="tabulation at 2025q1 lost people"):
        cut_runner.run(data, version, CUT, [TP])


def test_a_neighbourhood_has_a_middle_cell() -> None:
    with pytest.raises(ValueError, match="must have a middle cell, not 4"):
        CUT.model_validate({**CUT.model_dump(), "neighbourhood": 4})
