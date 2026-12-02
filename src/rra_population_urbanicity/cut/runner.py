"""Make a cut of a classification: `purun cut run VERSION SPEC`.

A fixed cut writes only its specification: whom it makes urban follows from
the classification's tabulations by class. A calibrated cut is solved for each
country (`calibrate.solve`) and writes, under classifications/<version>/cuts/
<name>/, for each time point:
- countries_<tp>.parquet: each country's target, how it was met (the split
  class, the threshold of the ranking, the pieces kept and dropped) and the
  share reached;
- urban_<tp>.tif: each cell of the class raster's window, 1 if urban, 0 if
  not, 255 with no class, under the country with most of the cell's people;
- border_cells_<tp>.parquet: row, col, country_id and urban for the cells two
  or more countries share, where the category is by cell and country;
- tabulations/<shapes>/<tp>.parquet: each unit's people, and its urban and
  rural people, for LSAE 1578's admin 2 and the units Populace is raked to.

Each country is cut from its own people in each cell, which M4's table of
people by cell and unit gives once its units are added up to countries. A
country's cells are those it has people in, and the cells of classes with a
cluster rule that the 1 km country raster gives it, so that empty cells of a
city still join its pieces. The ranking is physical: the people over land in
the square of cells around each cell, whatever their country, with land as
the classification counted it after its density-on-land rule.
"""

from pathlib import Path
from typing import Any

import click
import numpy as np
import numpy.typing as npt
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window
from rra_tools.cli_tools import with_output_directory
from rra_tools.shell_tools import mkdir
from scipy import ndimage

from rra_population_urbanicity import admin
from rra_population_urbanicity import constants as puc
from rra_population_urbanicity.classifiers.base import ClassScheme
from rra_population_urbanicity.classifiers.degurba import rules
from rra_population_urbanicity.classify import runner as classify_runner
from rra_population_urbanicity.cut import calibrate, cuts
from rra_population_urbanicity.cut.specification import (
    CalibratedCut,
    Cut,
    read_cut,
    write_cut,
)
from rra_population_urbanicity.data import UrbanicityData
from rra_population_urbanicity.grid import GridDefinition
from rra_population_urbanicity.specification import ClassificationSpecification
from rra_population_urbanicity.validate.classification_diff import class_window
from rra_population_urbanicity.validate.wup2025_shares import wup_tables

# The countries a calibrated cut is solved for, and the other units it is
# tabulated by.
COUNTRIES = "raking_gbd_2023"
LSAE = "lsae_1578_a2"
NODATA = 255
# A cell and a country make one key: the cell's flat index, shifted past the
# largest country location_id.
COUNTRY_BITS = 24
TOLERANCE = 1e-9

type FloatArray = npt.NDArray[np.float64]


def rule_for(
    cut: CalibratedCut,
    spec: ClassificationSpecification,
    scheme: ClassScheme,
    width: int,
) -> calibrate.Rule:
    """The calibration's rule: the scheme's order, the minimums and contiguities."""
    params = spec.degurba_parameters
    contiguity = {
        "urban_centre": params.uc_contiguity,
        "dense_urban_cluster": params.duc_contiguity,
        "semi_dense_urban_cluster": params.sduc_contiguity,
        "suburban": params.ucl_contiguity,
        "rural_cluster": params.rc_contiguity,
    }
    return calibrate.Rule(
        order=[c.code for c in scheme.classes if c.key != "water"],
        minimum={scheme.code(key): value for key, value in cut.minimum.items()},
        contiguity={scheme.code(key): value for key, value in contiguity.items()},
        default=[scheme.code(key) for key in scheme.default_cut],
        width=width,
    )


def ranking(
    data: UrbanicityData,
    spec: ClassificationSpecification,
    time_point: str,
    neighbourhood: int,
    window: Window,
) -> FloatArray:
    """People per km² of land in the square of cells around each cell of a window."""
    grid = spec.grid
    inputs = classify_runner.load_inputs(
        data, spec, time_point, grid.domain(grid.full_window)
    )
    prepared = rules.prepare(
        inputs, spec.degurba_parameters, classify_runner.built_per_person(inputs, spec)
    )
    people = ndimage.uniform_filter(inputs.population, neighbourhood, mode="constant")
    del inputs
    land = ndimage.uniform_filter(prepared.land, neighbourhood, mode="constant")
    del prepared
    result = np.divide(
        people, land * grid.cell_area_km2, out=np.zeros_like(people), where=land > 0
    )
    rows, cols = window.toslices()
    cropped: FloatArray = result[rows, cols].copy()
    return cropped


def country_raster(grid: GridDefinition) -> admin.LocationArray:
    """Each 1 km cell's country, the nearest one for a cell in none."""
    return admin.nearest_country_raster(grid, admin.SHAPES[COUNTRIES])


def targets(data: UrbanicityData, year: int) -> pd.Series:
    """Each country's target urban share, by location_id; NaN where WUP has none."""
    shapes = admin.SHAPES[COUNTRIES]
    _, national = wup_tables(data, year)
    iso3 = shapes.ihme_loc_ids().reindex(shapes.country_ids())
    return pd.Series(iso3.map(national).to_numpy(), index=iso3.index, dtype=float)


def table_rows(
    data: UrbanicityData,
    spec: ClassificationSpecification,
    shapes: str,
    time_point: str,
    window: Window,
) -> pd.DataFrame:
    """M4's people by cell and unit, on the window: flat, location_id, population."""
    path = (
        data.population_by_admin_root(spec.grid.name, spec.population, shapes)
        / f"{time_point}.parquet"
    )
    table = pd.read_parquet(path, columns=["row", "col", "location_id", "population"])
    row = table["row"].to_numpy() - int(window.row_off)
    col = table["col"].to_numpy() - int(window.col_off)
    inside = (row >= 0) & (row < window.height) & (col >= 0) & (col < window.width)
    return pd.DataFrame(
        {
            "flat": (row * int(window.width) + col)[inside].astype(np.int64),
            "location_id": table["location_id"].to_numpy()[inside],
            "population": table["population"].to_numpy()[inside],
        }
    )


def country_cells(
    rows: pd.DataFrame,
    codes: npt.NDArray[np.uint8],
    countries: admin.LocationArray,
    clustered: list[int],
) -> pd.DataFrame:
    """Each country's cells: flat, country_id and the country's people in each.

    The cells a country has people in, and the empty cells of clustered
    classes the country raster gives it.
    """
    parents = admin.unit_parents(admin.SHAPES[COUNTRIES])
    country_of = parents.set_index("location_id")["country_id"]
    peopled = (
        rows.assign(country_id=rows["location_id"].map(country_of))
        .groupby(["flat", "country_id"], as_index=False)["population"]
        .sum()
    )
    flat = np.flatnonzero(np.isin(codes, clustered).ravel())
    owner = countries.ravel()[flat].astype(np.int64)
    known = (peopled["flat"].to_numpy() << COUNTRY_BITS) + peopled[
        "country_id"
    ].to_numpy()
    new = (owner != admin.NO_UNIT) & ~np.isin((flat << COUNTRY_BITS) + owner, known)
    empty = pd.DataFrame(
        {"flat": flat[new], "country_id": owner[new], "population": 0.0}
    )
    cells = pd.concat([peopled, empty], ignore_index=True)
    return cells.sort_values(["country_id", "flat"], kind="stable").reset_index(
        drop=True
    )


def solve_countries(
    cells: pd.DataFrame,
    codes: npt.NDArray[np.uint8],
    rank: FloatArray,
    target: pd.Series,
    rule: calibrate.Rule,
    scheme: ClassScheme,
    cut: CalibratedCut,
) -> tuple[npt.NDArray[np.bool_], pd.DataFrame, dict[int, list[int]]]:
    """Solve each country: the urban cells, the table by country, the whole classes."""
    flat = cells["flat"].to_numpy()
    people = cells["population"].to_numpy()
    code = codes.ravel()[flat]
    cell_rank = rank.ravel()[flat]
    urban = np.zeros(flat.size, dtype=bool)
    starts = np.flatnonzero(np.r_[True, np.diff(cells["country_id"].to_numpy()) != 0])
    ends = np.r_[starts[1:], flat.size]
    iso3 = admin.SHAPES[COUNTRIES].ihme_loc_ids()
    minimum = {scheme.code(key): value for key, value in cut.minimum.items()}
    records, whole = [], {}
    for start, end in zip(starts, ends, strict=True):
        country = int(cells["country_id"].iloc[start])
        part = slice(start, end)
        goal = float(target.get(country, np.nan))
        solution = calibrate.solve(
            flat[part], people[part], code[part], cell_rank[part], goal, rule
        )
        urban[part] = solution.urban
        whole[country] = whole_classes(solution, rule)
        total = float(people[part].sum())
        reached = float(people[part][solution.urban].sum())
        records.append(
            {
                "country_id": country,
                "iso3": iso3.get(country),
                "population": total,
                "target": goal,
                "status": solution.status,
                "split_class": solution.split_class,
                "threshold": solution.threshold,
                "minimum": minimum.get(solution.split_class or -1, 0.0),
                "pieces_kept": solution.pieces_kept,
                "pieces_dropped": solution.pieces_dropped,
                "people_dropped": solution.people_dropped,
                "urban_population": reached,
                "urban_share": reached / total if total > 0 else np.nan,
            }
        )
    return urban, pd.DataFrame(records), whole


def whole_classes(solution: calibrate.Solution, rule: calibrate.Rule) -> list[int]:
    """The classes a country's cut makes urban whole, for cells it has no people in."""
    if solution.status == "no_target":
        return rule.default
    if solution.status in ("all_urban", "unreachable"):
        return rule.order
    if solution.split_class is None:
        return []
    above = rule.order[: rule.order.index(solution.split_class)]
    if solution.status == "short":
        return [*above, solution.split_class]
    return above


def category_raster(
    cells: pd.DataFrame,
    urban: npt.NDArray[np.bool_],
    codes: npt.NDArray[np.uint8],
    countries: admin.LocationArray,
    whole: dict[int, list[int]],
    nodata: int,
) -> npt.NDArray[np.uint8]:
    """Each cell's category under the country with most of its people."""
    ids = np.array(sorted(whole), dtype=np.int64)
    size = max(int(ids.max(initial=0)), int(countries.max())) + 1
    position = np.zeros(size, dtype=np.int64)
    position[ids] = np.arange(1, ids.size + 1)
    lookup = np.zeros((ids.size + 1, 256), dtype=bool)
    for i, country in enumerate(ids, start=1):
        lookup[i, whole[int(country)]] = True
    result = lookup[position[countries], codes].astype(np.uint8)
    main = cells.assign(urban=urban).sort_values("population", ascending=False)
    main = main.drop_duplicates("flat")
    result.ravel()[main["flat"].to_numpy()] = main["urban"].to_numpy()
    result[codes == nodata] = NODATA
    return result


def tabulate(
    rows: pd.DataFrame,
    country_of: pd.Series,
    categories: pd.DataFrame,
    main: pd.Series,
    classified: npt.NDArray[np.bool_],
) -> pd.DataFrame:
    """Each unit's people, and its urban and rural people, under the cut."""
    rows = rows.assign(country_id=rows["location_id"].map(country_of).astype(float))
    joined = rows.merge(
        categories.astype({"country_id": float, "urban": float}),
        on=["flat", "country_id"],
        how="left",
    )
    # A unit whose country has no category in the cell takes the cell's main one.
    value = joined["urban"].fillna(joined["flat"].map(main.astype(float)))
    urban = value.fillna(0.0).to_numpy() > 0
    has_class = classified[joined["flat"].to_numpy()]
    people = joined["population"]
    result = (
        joined.assign(
            urban_population=people.where(urban & has_class, 0.0),
            rural_population=people.where(~urban & has_class, 0.0),
        )
        .groupby("location_id", as_index=False)[cuts.COLUMNS[1:]]
        .sum()
    )
    return result[cuts.COLUMNS]


def lsae_countries() -> pd.Series:
    """Each LSAE admin 2 unit's country in the raking set, matched by ISO3."""
    lsae = admin.SHAPES[LSAE]
    raking = admin.SHAPES[COUNTRIES]
    by_iso3 = raking.ihme_loc_ids().reindex(raking.country_ids())
    raking_of = pd.Series(by_iso3.index, index=by_iso3.to_numpy())
    # A code several places share, such as the placeholder ZZZ, names none.
    raking_of = raking_of[~raking_of.index.duplicated(keep=False)]
    parents = admin.unit_parents(lsae).set_index("location_id")["country_id"]
    return parents.map(lsae.ihme_loc_ids()).map(raking_of)


def write_raster(
    path: Path,
    values: npt.NDArray[np.uint8],
    spec: ClassificationSpecification,
    window: Window,
) -> None:
    profile = classify_runner.raster_profile(values, spec.grid, window, NODATA)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values, 1)


def calibrate_time_point(
    data: UrbanicityData,
    version: str,
    cut: CalibratedCut,
    time_point: str,
    countries: admin.LocationArray,
) -> dict[str, Any]:
    root = data.classification_root(version)
    spec = ClassificationSpecification.from_yaml(root / "specification.yaml")
    scheme = ClassScheme.from_yaml(root / "scheme.yaml")
    class_path = data.class_raster_path(version, time_point)
    window = class_window(class_path, spec)
    with rasterio.open(class_path) as src:
        codes = src.read(1)
    window_countries = countries[window.toslices()]
    rule = rule_for(cut, spec, scheme, int(window.width))
    clustered = list(rule.contiguity)
    raking_rows = table_rows(data, spec, COUNTRIES, time_point, window)
    cells = country_cells(raking_rows, codes, window_countries, clustered)
    rank = ranking(data, spec, time_point, cut.neighbourhood, window)
    urban, table, whole = solve_countries(
        cells, codes, rank, targets(data, int(time_point[:4])), rule, scheme, cut
    )

    out_dir = cuts.cut_root(data, version, cut.name)
    mkdir(out_dir, parents=True, exist_ok=True)
    table.to_parquet(out_dir / f"countries_{time_point}.parquet", index=False)
    raster = category_raster(
        cells, urban, codes, window_countries, whole, scheme.nodata
    )
    write_raster(out_dir / f"urban_{time_point}.tif", raster, spec, window)
    shared = cells["flat"].duplicated(keep=False).to_numpy()
    border = cells[shared].assign(urban=urban[shared])
    pd.DataFrame(
        {
            "row": border["flat"] // int(window.width) + int(window.row_off),
            "col": border["flat"] % int(window.width) + int(window.col_off),
            "country_id": border["country_id"],
            "urban": border["urban"],
        }
    ).to_parquet(out_dir / f"border_cells_{time_point}.parquet", index=False)

    categories = cells[["flat", "country_id"]].assign(urban=urban)
    main = (
        categories.assign(population=cells["population"])
        .sort_values("population", ascending=False)
        .drop_duplicates("flat")
        .set_index("flat")["urban"]
    )
    classified = (codes != scheme.nodata).ravel()
    raking_country = admin.unit_parents(admin.SHAPES[COUNTRIES]).set_index(
        "location_id"
    )["country_id"]
    unit_sets = {
        COUNTRIES: (raking_rows, raking_country),
        LSAE: (table_rows(data, spec, LSAE, time_point, window), lsae_countries()),
    }
    totals = {}
    for shapes, (rows, country_of) in unit_sets.items():
        result = tabulate(rows, country_of, categories, main, classified)
        path = out_dir / "tabulations" / shapes / f"{time_point}.parquet"
        mkdir(path.parent, parents=True, exist_ok=True)
        result.to_parquet(path, index=False)
        totals[shapes] = {
            "people": float(result["population"].sum()),
            "urban_share": float(
                result["urban_population"].sum() / result["population"].sum()
            ),
        }
        if abs(
            totals[shapes]["people"] - float(rows["population"].sum())
        ) > TOLERANCE * max(float(rows["population"].sum()), 1.0):
            msg = f"The {shapes} tabulation at {time_point} lost people."
            raise ValueError(msg)
    calibrated = table[table["status"].isin(["calibrated", "short"])]
    gap = (calibrated["urban_share"] - calibrated["target"]).abs() * 100
    return {
        "statuses": {str(k): int(v) for k, v in table["status"].value_counts().items()},
        "tabulations": totals,
        "gap_points": {
            "median": float(gap.median()) if gap.size else None,
            "largest": {
                str(row.iso3): round(float(abs(row.urban_share - row.target) * 100), 3)
                for row in calibrated.assign(gap=gap)
                .sort_values("gap", ascending=False)
                .head(10)
                .itertuples()
            },
        },
        "people_dropped": float(table["people_dropped"].sum()),
    }


def run(
    data: UrbanicityData, version: str, cut: Cut, time_points: list[str] | None
) -> dict[str, Any]:
    root = data.classification_root(version)
    spec = ClassificationSpecification.from_yaml(root / "specification.yaml")
    scheme = ClassScheme.from_yaml(root / "scheme.yaml")
    keys = [c.key for c in scheme.classes]
    named = cut.urban if not isinstance(cut, CalibratedCut) else list(cut.minimum)
    if unknown := sorted(set(named) - set(keys)):
        msg = f"The {scheme.name} scheme has no classes {unknown}."
        raise ValueError(msg)
    out_dir = cuts.cut_root(data, version, cut.name)
    saved = out_dir / "specification.yaml"
    cut = cut.model_copy(update={"classification": version})
    if saved.exists() and read_cut(saved) != cut:
        msg = f"{version} already has a different cut named {cut.name}."
        raise ValueError(msg)
    mkdir(out_dir, parents=True, exist_ok=True)
    write_cut(cut, saved)
    manifest: dict[str, Any] = {"version": version, "cut": cut.name, "time_points": {}}
    if isinstance(cut, CalibratedCut):
        if not scheme.ordered:
            msg = (
                f"The {scheme.name} scheme is not ordered, so it cannot be calibrated."
            )
            raise ValueError(msg)
        countries = country_raster(spec.grid)
        for time_point in time_points or spec.time_points:
            manifest["time_points"][time_point] = calibrate_time_point(
                data, version, cut, time_point, countries
            )
        path = out_dir / "manifest.yaml"
        stored = yaml.safe_load(path.read_text()) if path.exists() else {}
        manifest["time_points"] = {
            **stored.get("time_points", {}),
            **manifest["time_points"],
        }
        path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    return manifest


@click.command()
@click.argument("version")
@click.argument(
    "specification", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--time-point",
    "time_points",
    multiple=True,
    help="A time point to cut; all of the classification's if none.",
)
@with_output_directory(puc.URBANICITY_ROOT)
def cut_run(
    version: str, specification: Path, time_points: tuple[str, ...], output_dir: str
) -> None:
    """Make a cut of a classification."""
    manifest = run(
        UrbanicityData(output_dir), version, read_cut(specification), list(time_points)
    )
    for time_point, result in manifest["time_points"].items():
        print(
            f"{time_point}: {result['statuses']}; median gap "
            f"{result['gap_points']['median']:.3f} points; urban "
            f"{result['tabulations'][LSAE]['urban_share']:.1%}"
        )
