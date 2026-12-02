"""Run a classification specification and write it as a new version.

A run writes, under classifications/<version>/:
- specification.yaml: the specification with its version, resolved grid and
  resolved parameters;
- scheme.yaml: what the class codes mean;
- manifest.yaml: what the run resolved from the data (the built-up threshold
  and the built-up per person, for each time point), the region if the run
  was limited to one, and the number of cells in each class;
- classes/<time_point>.tif: the class raster for each time point;
- urban_centres/<time_point>.tif: each cell's urban-centre id, 0 outside
  urban centres, matching `cluster_id` in the cluster table. Centres that
  touch stay separate here, which the class raster cannot show;
- urban_clusters/<time_point>.tif: each cell's level-1 urban-cluster id, 0
  outside them, matching `cluster_id` in the cluster table. An urban cluster
  leaves out class 23 cells below `ucl_density`, so it cannot be labelled
  again from the class raster;
- clusters/<time_point>.parquet: the clusters of each time point (see
  `clusters.cluster_table`).
"""

import datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import click
import numpy as np
import rasterio
import yaml
from rasterio import windows
from rasterio.windows import Window
from rra_tools.cli_tools import with_output_directory
from rra_tools.shell_tools import mkdir

from rra_population_urbanicity import constants as puc
from rra_population_urbanicity.classifiers.base import ClassScheme
from rra_population_urbanicity.classifiers.degurba import clusters, rules
from rra_population_urbanicity.classifiers.degurba.scheme import DEGURBA_L2
from rra_population_urbanicity.classify import kernel
from rra_population_urbanicity.data import UrbanicityData
from rra_population_urbanicity.grid import BoolArray, GridDefinition
from rra_population_urbanicity.inputs import grids
from rra_population_urbanicity.specification import (
    ClassificationSpecification,
    KernelDensityMethod,
)

# Tiles of the output rasters, in cells.
BLOCK_SIZE = 512
# The files a run writes for each time point, under its version directory.
OUTPUTS = {
    "classes": "classes/<time_point>.tif",
    "urban_centres": "urban_centres/<time_point>.tif",
    "urban_clusters": "urban_clusters/<time_point>.tif",
    "clusters": "clusters/<time_point>.parquet",
}


def reserve_version(root: Path) -> str:
    """Claim the next version for today, YYYY_MM_DD.NNN, by creating its directory.

    Creating a directory is atomic, so two runs started together cannot claim
    the same version.
    """
    mkdir(root, parents=True, exist_ok=True)
    # The local date, as rra-population-model uses for its versions.
    today = datetime.datetime.now(tz=datetime.UTC).astimezone().strftime("%Y_%m_%d")
    taken = [int(path.name.split(".")[-1]) for path in root.glob(f"{today}.*")]
    number = max(taken, default=0) + 1
    while True:
        version = f"{today}.{number:03d}"
        try:
            mkdir(root / version)
        except FileExistsError:
            number += 1
        else:
            return version


def load_inputs(
    data: UrbanicityData,
    spec: ClassificationSpecification,
    time_point: str,
    domain: BoolArray,
) -> rules.DegurbaInputs:
    """The inputs of one time point on the whole grid.

    `domain` is the cells the grid's projection covers. Cells just outside it
    that hold people, land or built-up are classified too, so nobody is left
    without a class.
    """
    grid, window = spec.grid, spec.grid.full_window
    population = grids.load(
        data, "population", spec.population, grid, time_point, window
    )
    land = grids.load(data, "land", spec.land, grid, time_point, window)
    if spec.built is None:
        built = np.zeros_like(population)
    else:
        built = grids.load(data, "built", spec.built, grid, time_point, window)
    domain = domain | (population > 0) | (land > 0) | (built > 0)
    return rules.DegurbaInputs(population, land, built, domain, grid.cell_area_km2)


def crop(inputs: rules.DegurbaInputs, window: Window) -> rules.DegurbaInputs:
    rows, cols = window.toslices()
    return rules.DegurbaInputs(
        inputs.population[rows, cols],
        inputs.land[rows, cols],
        inputs.built[rows, cols],
        inputs.domain[rows, cols],
        inputs.cell_area_km2,
    )


def built_per_person(
    inputs: rules.DegurbaInputs, spec: ClassificationSpecification
) -> float | None:
    if spec.degurba_parameters.density_on_land != "built_up_and_population":
        return None
    return rules.built_per_person(inputs.population, inputs.built)


def built_threshold(
    inputs: rules.DegurbaInputs, spec: ClassificationSpecification
) -> float:
    """The optimal built-up threshold computed on one time point's inputs."""
    params = spec.degurba_parameters
    prepared = rules.prepare(inputs, params, built_per_person(inputs, spec))
    return rules.optimal_built_threshold(inputs.population, prepared, params)


def fixed_built_threshold(
    data: UrbanicityData, spec: ClassificationSpecification, domain: BoolArray
) -> float | None:
    """The built-up threshold, if one value serves every time point.

    None if the built-up criterion is off, or if each time point computes its
    own threshold.
    """
    params = spec.degurba_parameters
    if not (params.uc_built_criterion or params.duc_built_criterion):
        return None
    if params.built_threshold != "optimal":
        return params.built_threshold
    if params.built_threshold_epoch == "each_time_point":
        return None
    inputs = load_inputs(data, spec, params.built_threshold_epoch, domain)
    return built_threshold(inputs, spec)


def raster_profile(
    values: rules.CodeArray | rules.LabelArray,
    grid: GridDefinition,
    window: Window,
    nodata: int | None,
) -> dict[str, Any]:
    return {
        "driver": "GTiff",
        "height": values.shape[0],
        "width": values.shape[1],
        "count": 1,
        "dtype": values.dtype.name,
        "crs": grid.crs,
        "transform": windows.transform(window, grid.transform),
        "nodata": nodata,
        "tiled": True,
        "blockxsize": BLOCK_SIZE,
        "blockysize": BLOCK_SIZE,
        "compress": "deflate",
    }


def write_classes(
    path: Path,
    codes: rules.CodeArray,
    grid: GridDefinition,
    window: Window,
    scheme: ClassScheme,
) -> None:
    mkdir(path.parent, parents=True, exist_ok=True)
    colours = {
        c.code: (*(int(c.colour[i : i + 2], 16) for i in (1, 3, 5)), 255)
        for c in scheme.classes
    }
    with rasterio.open(
        path, "w", **raster_profile(codes, grid, window, scheme.nodata)
    ) as dst:
        dst.write(codes, 1)
        dst.write_colormap(1, colours)


def write_ids(
    path: Path, ids: rules.LabelArray, grid: GridDefinition, window: Window
) -> None:
    mkdir(path.parent, parents=True, exist_ok=True)
    with rasterio.open(path, "w", **raster_profile(ids, grid, window, None)) as dst:
        dst.write(ids, 1)


def run(
    spec: ClassificationSpecification, data: UrbanicityData, region: str | None
) -> str:
    """Run a specification and return the version it was written as."""
    version = reserve_version(data.classifications_root)
    if isinstance(spec.method, KernelDensityMethod):
        kernel.run(spec, data, version, region)
        return version
    grid = spec.grid
    params = spec.degurba_parameters
    root = data.classification_root(version)
    window = grid.full_window
    if region is not None:
        window = grid.window_for_bounds(*puc.REGIONS[region])

    domain = grid.domain(grid.full_window)
    fixed_threshold = fixed_built_threshold(data, spec, domain)
    resolved: dict[str, dict[str, Any]] = {}
    for time_point in spec.time_points:
        inputs = load_inputs(data, spec, time_point, domain)
        per_person = built_per_person(inputs, spec)
        threshold = fixed_threshold
        if threshold is None and (
            params.uc_built_criterion or params.duc_built_criterion
        ):
            threshold = built_threshold(inputs, spec)
        cropped = crop(inputs, window)
        del inputs
        classification = rules.classify(
            cropped,
            params,
            built_threshold=threshold,
            built_per_person=per_person,
        )
        codes = classification.codes
        write_classes(
            data.class_raster_path(version, time_point), codes, grid, window, DEGURBA_L2
        )
        write_ids(
            data.urban_centre_raster_path(version, time_point),
            classification.urban_centres,
            grid,
            window,
        )
        write_ids(
            data.urban_cluster_raster_path(version, time_point),
            classification.urban_clusters,
            grid,
            window,
        )
        table_path = data.cluster_table_path(version, time_point)
        mkdir(table_path.parent, parents=True, exist_ok=True)
        transform = windows.transform(window, grid.transform)
        table = clusters.cluster_table(
            classification, cropped, params, transform, grid.crs
        )
        table.to_parquet(table_path, index=False)
        del cropped, classification
        values, counts = np.unique(codes, return_counts=True)
        resolved[time_point] = {
            "built_threshold": threshold,
            "built_per_person": per_person,
            "cells_by_class": {
                int(v): int(n) for v, n in zip(values, counts, strict=True)
            },
        }

    spec.model_copy(update={"version": version}).to_yaml(root / "specification.yaml")
    DEGURBA_L2.to_yaml(root / "scheme.yaml")
    manifest = {
        "version": version,
        "created": datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds"),
        "package_version": package_version("rra-population-urbanicity"),
        "region": None
        if region is None
        else {
            "name": region,
            "bounds": list(puc.REGIONS[region]),
            "window": [window.row_off, window.col_off, window.height, window.width],
        },
        # With no built-up layer, the on-land test reads built-up as zero.
        "built_up_layer": "none: read as zero"
        if spec.built is None
        else "from the specification",
        "outputs": OUTPUTS,
        "time_points": resolved,
    }
    (root / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    return version


@click.command()
@click.argument(
    "specification", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--region",
    type=click.Choice(sorted(puc.REGIONS)),
    help=(
        "Classify only this region, for development. The built-up threshold "
        "and built-up per person are still computed on the whole grid."
    ),
)
@with_output_directory(puc.URBANICITY_ROOT)
def classify_run(specification: Path, region: str | None, output_dir: str) -> None:
    """Run a classification specification and write it as a new version."""
    spec = ClassificationSpecification.from_yaml(specification)
    print(run(spec, UrbanicityData(output_dir), region))


@click.command()
@click.argument("version")
@click.option(
    "--region",
    type=click.Choice(sorted(puc.REGIONS)),
    help="The region the run was limited to, if it was.",
)
@with_output_directory(puc.URBANICITY_ROOT)
def classify_resume(version: str, region: str | None, output_dir: str) -> None:
    """Complete a pixel method's run whose blocks did not all finish."""
    data = UrbanicityData(output_dir)
    root = data.classification_root(version)
    spec = ClassificationSpecification.from_yaml(root / "specification.yaml")
    if not isinstance(spec.method, KernelDensityMethod):
        msg = f"{version} is a {spec.method.name} run, which has no blocks to resume."
        raise click.UsageError(msg)
    if (root / "manifest.yaml").exists():
        msg = f"{version} is complete."
        raise click.UsageError(msg)
    kernel.complete(data, version, region)
    print(version)
