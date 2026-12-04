"""Panels of fixed areas: where the people are, and how each classification divides them.

One figure for each area and time point, in three columns.
- The first row: the people in each 40 m pixel; the main building type in each
  pixel, from Open Building Map; and a table of how the area divides.
- Then a row for each classification, one or two: its classes, its default
  cut, and a third panel. For the first classification, that is its
  calibrated cut, or a note that it has none. For the second, it is the two
  classifications' default cuts against each other: urban under both, under
  one only, or under neither.
- The table counts the people and the land in each part of the pair the
  figure compares: the two default cuts, or, with one classification, its
  default cut against its calibrated cut.

A grid method's 1 km classes, and a calibrated cut's categories, are shown
through the pixel view, so each pixel has its cell's; a pixel method's classes
are computed for the area. Under the calibrated cut, one line says how the
country holding most of the area's people was cut. Water in the comparison is
pixels under half land in GHS-LAND at 100 m: a 1 km cell's class covers its
water too. In the United States, the Census's 2020 urban areas are outlined.

The figures are drawn with ground proportions. On the cylindrical model grid a
pixel is 40 m times cos φ wide and 40 m over cos φ tall on the ground, so it is
drawn 1/cos² φ times as tall as it is wide, at the area's middle latitude.

Written to classifications/<first version>/validation/aoi_panels/<time point>/
as <area>.png, with <area>.yaml: the table, each cut's urban share of people,
and the building footprint by type in the pixels outside each default cut.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import geopandas as gpd
import matplotlib as mpl
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyproj
import yaml
from affine import Affine
from matplotlib import colors, patches
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from rasterio import features
from rasterio.windows import Window
from rra_tools.cli_tools import with_output_directory
from rra_tools.shell_tools import mkdir
from shapely.geometry import box

from rra_population_urbanicity import admin
from rra_population_urbanicity import constants as puc
from rra_population_urbanicity.classifiers.base import ClassScheme
from rra_population_urbanicity.classify import kernel
from rra_population_urbanicity.cut import cuts
from rra_population_urbanicity.cut.specification import CalibratedCut
from rra_population_urbanicity.data import UrbanicityData
from rra_population_urbanicity.inputs import blocks
from rra_population_urbanicity.inputs.blocks import MODEL_CRS
from rra_population_urbanicity.inputs.providers import obm
from rra_population_urbanicity.inputs.providers.model_grid import read_window
from rra_population_urbanicity.reference import us_census
from rra_population_urbanicity.specification import (
    ClassificationSpecification,
    KernelDensityMethod,
    PopulaceSource,
)
from rra_population_urbanicity.tabulate.pixel_view import window_classes

mpl.use("Agg")


@dataclass(frozen=True)
class Area:
    title: str
    # (west, south, east, north) in degrees.
    bounds: tuple[float, float, float, float]


AREAS = {
    # The motivating example for counting density over land.
    "west_seattle": Area("West Seattle", (-122.45, 47.48, -122.25, 47.62)),
    "redmond": Area("Redmond, Washington", (-122.20, 47.60, -121.98, 47.74)),
    "lusaka": Area("Lusaka", (28.15, -15.55, 28.45, -15.30)),
    "zinder": Area("Zinder", (8.92, 13.73, 9.06, 13.87)),
    "kano": Area("Kano", (8.40, 11.88, 8.65, 12.12)),
    "dhaka": Area("Dhaka", (90.0, 23.5, 90.8, 24.2)),
    "nile_delta": Area("The Nile delta", (30.90, 30.60, 31.30, 30.95)),
    "yogyakarta": Area("Yogyakarta, Java", (110.25, -7.95, 110.55, -7.65)),
}
METHOD_NAMES = {"degurba_r2023a": "DEGURBA", "kernel_density": "Kernel"}
# How a method is named within a sentence.
IN_A_SENTENCE = {"Kernel": "the kernel"}
UNIT_NOTES = {"degurba_r2023a": "1 km cells", "kernel_density": "40 m pixels"}
URBAN, NOT_URBAN, OUTLINE, WATER = "#E31A1C", "#E8E8E8", "#000000", "#FFFFFF"
BOTH, ONLY_FIRST, ONLY_SECOND, NEITHER = "#F3C6C6", "#00796B", "#E66101", "#EFEFEF"
LAND_MIN = 0.5
# Lengths a scale bar can take, in km; it takes the one nearest a sixth of
# the panel's width.
SCALE_BARS_KM = (0.5, 1, 2, 5, 10, 20, 50, 100)
# Layout, in inches.
PANEL_WIDTH, LEFT, GAP, TOP, BOTTOM, HEAD, BAND = 4.7, 0.3, 0.4, 1.0, 0.1, 0.32, 0.8
DPI = 115

type BoolArray = npt.NDArray[np.bool_]
type CodeArray = npt.NDArray[np.uint8]
type FloatArray = npt.NDArray[np.float32]


@dataclass
class View:
    """One classification on the pixels of an area."""

    version: str
    name: str
    note: str
    scheme: ClassScheme
    codes: CodeArray
    urban: BoolArray
    calibrated: BoolArray | None
    cut_line: str | None


@dataclass
class Scene:
    """What an area holds, and each classification of it."""

    name: str
    area: Area
    window: Window
    time_point: str
    surface: str
    people: FloatArray
    land: FloatArray
    density: FloatArray | None
    country: str | None
    outline: BoolArray | None
    views: list[View]


def area_window(bounds: tuple[float, float, float, float]) -> Window:
    """The window of the model grid covering a longitude/latitude box."""
    to_model = pyproj.Transformer.from_crs("EPSG:4326", MODEL_CRS, always_xy=True)
    x0, y0, x1, y1 = to_model.transform_bounds(*bounds)
    col0, row0 = ~blocks.MODEL_TRANSFORM @ (x0, y1)
    col1, row1 = ~blocks.MODEL_TRANSFORM @ (x1, y0)
    return Window(
        int(col0),
        int(row0),
        int(np.ceil(col1)) - int(col0),
        int(np.ceil(row1)) - int(row0),
    )


def window_transform(window: Window) -> Affine:
    return blocks.MODEL_TRANSFORM @ Affine.translation(window.col_off, window.row_off)


def classes(
    data: UrbanicityData,
    version: str,
    spec: ClassificationSpecification,
    scheme: ClassScheme,
    window: Window,
    time_point: str,
) -> CodeArray:
    """A classification's classes on the pixels of a window."""
    if isinstance(spec.method, KernelDensityMethod) and isinstance(
        spec.population, PopulaceSource
    ):
        codes, _ = kernel.classify_window(
            data, spec.method.parameters, spec.population, window, time_point
        )
        return codes
    return window_classes(
        window_transform(window),
        (int(window.height), int(window.width)),
        spec.grid,
        data.class_raster_path(version, time_point),
        scheme.nodata,
    )


def main_country(
    data: UrbanicityData, window: Window, people: FloatArray
) -> tuple[int, str] | None:
    """The country holding most of a window's people, by the raking units."""
    shapes = "raking_gbd_2023"
    units = read_window(
        lambda block: data.admin_block_path(shapes, block.key), window, fill=0.0
    ).astype(np.int64)
    country_of = admin.unit_parents(admin.SHAPES[shapes]).set_index("location_id")
    countries = pd.Series(units.ravel()).map(country_of["country_id"])
    by_country = pd.Series(people.ravel()).groupby(countries).sum()
    if by_country.empty or by_country.max() <= 0:
        return None
    country = int(by_country.idxmax())
    return country, str(admin.SHAPES[shapes].ihme_loc_ids().get(country))


def cut_line(row: pd.Series, scheme: ClassScheme, neighbourhood: int) -> str:
    """One line on how a country was cut."""
    target = f"{row['iso3']}: target {100 * row['target']:.1f}% urban."
    labels = {c.code: c.label.lower() for c in scheme.classes}
    status = row["status"]
    if status == "calibrated":
        return (
            f"{target} The {labels[int(row['split_class'])]} class is split\n"
            f"at {row['threshold']:,.0f} people per km² of land in the "
            f"{neighbourhood} × {neighbourhood} cells around a cell."  # noqa: RUF001
        )
    if status == "short":
        return (
            f"{target} The {labels[int(row['split_class'])]} class is kept whole:\n"
            "the minimum for a piece leaves too few people to split it."
        )
    return {
        "all_urban": f"{target} Every class is urban.",
        "none_urban": f"{target} No class is urban.",
        "no_target": f"{row['iso3']}: no target; the default cut.",
    }.get(str(status), target)


def view_of(
    data: UrbanicityData,
    version: str,
    window: Window,
    time_point: str,
    cut: str | None,
    country: int | None,
) -> View:
    root = data.classification_root(version)
    spec = ClassificationSpecification.from_yaml(root / "specification.yaml")
    scheme = ClassScheme.from_yaml(root / "scheme.yaml")
    codes = classes(data, version, spec, scheme, window, time_point)
    urban = np.isin(codes, [scheme.code(key) for key in scheme.default_cut])
    calibrated, line = None, None
    raster = (
        cuts.cut_root(data, version, cut) / f"urban_{time_point}.tif" if cut else None
    )
    if cut and raster is not None and raster.exists():
        categories = window_classes(
            window_transform(window),
            (int(window.height), int(window.width)),
            spec.grid,
            raster,
            255,
        )
        calibrated = categories == 1
        cut_spec = cuts.read(data, version, cut)
        table = pd.read_parquet(
            cuts.cut_root(data, version, cut) / f"countries_{time_point}.parquet"
        )
        match = table[table["country_id"] == country]
        if isinstance(cut_spec, CalibratedCut) and not match.empty:
            line = cut_line(match.iloc[0], scheme, cut_spec.neighbourhood)
    return View(
        version=version,
        name=METHOD_NAMES.get(spec.method.name, spec.method.name),
        note=UNIT_NOTES.get(spec.method.name, ""),
        scheme=scheme,
        codes=codes,
        urban=urban,
        calibrated=calibrated,
        cut_line=line,
    )


def urban_area_outlines(data: UrbanicityData, window: Window) -> BoolArray:
    """The edges of the Census's urban areas on the pixels of a window."""
    transform = window_transform(window)
    shape = (int(window.height), int(window.width))
    west, north = transform @ (0, 0)
    east, south = transform @ (shape[1], shape[0])
    area = gpd.GeoSeries([box(west, south, east, north)], crs=MODEL_CRS)
    shapes = gpd.read_file(
        us_census.urban_areas_path(data), bbox=area.to_crs("EPSG:4269").iloc[0]
    ).to_crs(MODEL_CRS)
    edges = np.zeros(shape, dtype=bool)
    if shapes.empty:
        return edges
    inside = features.rasterize(
        shapes.geometry, out_shape=shape, transform=transform, fill=0, default_value=1
    ).astype(bool)
    edges[1:] |= inside[1:] != inside[:-1]
    edges[:, 1:] |= inside[:, 1:] != inside[:, :-1]
    return edges


def scene_of(
    data: UrbanicityData,
    versions: list[str],
    name: str,
    area: Area,
    time_point: str,
    cut: str | None,
) -> Scene:
    window = area_window(area.bounds)
    specs = [
        ClassificationSpecification.from_yaml(
            data.classification_root(v) / "specification.yaml"
        )
        for v in versions
    ]
    populace = [s.population for s in specs if isinstance(s.population, PopulaceSource)]
    if not populace:
        msg = "The panels need a classification of the Populace surface."
        raise ValueError(msg)
    people, _ = kernel.read_population(
        populace[0], time_point, window, puc.POPULATION_MODEL_ROOT
    )
    country = main_country(data, window, people)
    iso3 = country[1] if country else None
    return Scene(
        name=name,
        area=area,
        window=window,
        time_point=time_point,
        surface=populace[0].model_version,
        people=people,
        land=kernel.read_land(data, window),
        density=obm.densities(window) if obm.covered(window) else None,
        country=iso3,
        outline=urban_area_outlines(data, window) if iso3 == "USA" else None,
        views=[
            view_of(data, v, window, time_point, cut, country[0] if country else None)
            for v in versions
        ],
    )


def comparison(scene: Scene) -> tuple[str, list[tuple[str, BoolArray, str]]]:
    """The pair the figure compares: a title, and each part with its colour."""
    first = scene.views[0]
    if len(scene.views) > 1:
        second = scene.views[1]
        title = "How the two methods divide the area, default cuts"
        a, b, a_name, b_name = first.urban, second.urban, first.name, second.name
    elif first.calibrated is not None:
        title = "How the two cuts divide the area"
        a, b, a_name, b_name = first.urban, first.calibrated, "Default", "Calibrated"
    else:
        return "Urban under the default cut", [
            ("Urban", first.urban, URBAN),
            ("Not urban", ~first.urban, NOT_URBAN),
        ]
    return title, [
        ("Both", a & b, BOTH),
        (f"{a_name} only", a & ~b, ONLY_FIRST),
        (f"{b_name} only", ~a & b, ONLY_SECOND),
        ("Neither", ~a & ~b, NEITHER),
    ]


def statistics(scene: Scene) -> dict[str, Any]:
    """The table's figures, the cuts' urban shares and what stands outside them."""
    people, on_land = scene.people, scene.land >= LAND_MIN
    km2 = (blocks.PIXEL_SIZE / 1000) ** 2
    total = float(people.sum())
    _, parts = comparison(scene)
    result: dict[str, Any] = {
        "area": scene.name,
        "time_point": scene.time_point,
        "country": scene.country,
        "people": total,
        "land_km2": float(on_land.sum() * km2),
        "parts": {
            label: {
                "people": float(people[mask].sum()),
                "land_km2": float((mask & on_land).sum() * km2),
            }
            for label, mask, _ in parts
        },
        "urban_share_of_people": {},
        "outside_the_default_cut": {},
    }
    for view in scene.views:
        cuts_ = {"default": view.urban}
        if view.calibrated is not None:
            cuts_["calibrated"] = view.calibrated
        for cut_name, mask in cuts_.items():
            result["urban_share_of_people"][f"{view.name}, {cut_name}"] = (
                float(people[mask].sum()) / total if total else None
            )
        outside = ~view.urban & (view.codes != view.scheme.nodata)
        entry: dict[str, Any] = {"people": float(people[outside].sum())}
        if scene.density is not None:
            footprint = scene.density[:, outside].sum(axis=1) * km2
            entry["footprint_km2"] = {
                label: round(float(value), 3)
                for (label, _), value in zip(
                    obm.PARENTS.values(), footprint, strict=True
                )
            }
        result["outside_the_default_cut"][view.name] = entry
    return result


def rgb(mask: BoolArray, outline: BoolArray | None) -> npt.NDArray[np.float64]:
    """Urban and not urban, with the Census's urban areas outlined."""
    image = np.where(mask[..., None], colors.to_rgb(URBAN), colors.to_rgb(NOT_URBAN))
    return outlined(image, outline)


def outlined(
    image: npt.NDArray[np.float64], outline: BoolArray | None
) -> npt.NDArray[np.float64]:
    if outline is not None:
        image = image.copy()
        image[outline | np.roll(outline, 1, axis=1)] = colors.to_rgb(OUTLINE)
    return image


def legend(axis: Axes, entries: list[tuple[str, str]], ncol: int = 3) -> None:
    axis.legend(
        handles=[
            patches.Patch(facecolor=c, edgecolor="#888888", linewidth=0.4, label=label)
            for label, c in entries
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=ncol,
        fontsize=8,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.3,
    )


def cut_entries(outline: BoolArray | None) -> list[tuple[str, str]]:
    entries = [("Urban", URBAN), ("Not urban", NOT_URBAN)]
    if outline is not None:
        entries.append(("Edge of the Census's 2020 urban area", OUTLINE))
    return entries


def empty(axis: Axes, text: str) -> None:
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_facecolor("#F7F7F7")
    axis.text(0.5, 0.5, text, fontsize=11, ha="center", va="center")


def draw_people(figure: Figure, axis: Axes, scene: Scene, height: float) -> None:
    people = scene.people
    image = axis.imshow(
        np.where(people > 0, people, np.nan),
        norm=colors.LogNorm(vmin=0.1, vmax=max(float(people.max()), 1.0)),
        cmap="viridis",
        interpolation="nearest",
        aspect="auto",
    )
    axis.set_title(
        f"People per 40 m pixel, {scene.time_point}", loc="left", fontsize=11.5
    )
    place = axis.get_position()
    bar = figure.colorbar(
        image,
        cax=figure.add_axes(
            (
                place.x0 + place.width * 0.2,
                place.y0 - 0.33 / height,
                place.width * 0.6,
                0.11 / height,
            )
        ),
        orientation="horizontal",
    )
    bar.ax.tick_params(labelsize=8)
    latitude = (scene.area.bounds[1] + scene.area.bounds[3]) / 2
    pixel_m = blocks.PIXEL_SIZE * math.cos(math.radians(latitude))
    width_km = pixel_m * scene.window.width / 1000
    bar_km = min(SCALE_BARS_KM, key=lambda km: abs(km - width_km / 6))
    length = bar_km / width_km
    axis.add_patch(
        patches.Rectangle(
            (0.015, 0.015),
            length + 0.03,
            0.08,
            transform=axis.transAxes,
            facecolor="white",
            edgecolor="#999999",
            linewidth=0.5,
            zorder=5,
        )
    )
    axis.plot(
        [0.03, 0.03 + length],
        [0.035, 0.035],
        color="black",
        lw=2.5,
        transform=axis.transAxes,
        zorder=6,
    )
    axis.text(
        0.03 + length / 2,
        0.047,
        f"{bar_km:g} km",
        fontsize=8.5,
        va="bottom",
        ha="center",
        transform=axis.transAxes,
        zorder=6,
    )


def draw_buildings(axis: Axes, scene: Scene) -> None:
    axis.set_title(
        "Building types: OBM, the main type in each pixel", loc="left", fontsize=11.5
    )
    if scene.density is None:
        empty(axis, "No Open Building Map types here")
        return
    main = obm.main_type(scene.density)
    palette = np.full((256, 3), 1.0)
    entries = []
    for i, (label, colour) in enumerate(obm.PARENTS.values()):
        palette[i] = colors.to_rgb(colour)
        if (main == i).any():
            entries.append((label, colour))
    axis.imshow(palette[main], interpolation="nearest", aspect="auto")
    legend(axis, entries, ncol=4)


def draw_table(axis: Axes, scene: Scene, stats: dict[str, Any]) -> None:
    title, parts = comparison(scene)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(title, loc="left", fontsize=11.5)
    axis.text(0.03, 0.80, "Urban under", fontsize=10, ha="left", weight="bold")
    for x, label in (
        (0.52, "People"),
        (0.64, "share"),
        (0.86, "Land, km²"),
        (0.98, "share"),
    ):
        axis.text(x, 0.80, label, fontsize=10, ha="right", weight="bold")
    axis.plot([0.03, 0.98], [0.77, 0.77], color="#999999", lw=0.6)
    for i, (label, _, colour) in enumerate(parts):
        y = 0.67 - i * 0.105
        part = stats["parts"][label]
        axis.add_patch(
            patches.Rectangle(
                (0.03, y - 0.012),
                0.04,
                0.05,
                facecolor=colour,
                edgecolor="#888888",
                linewidth=0.4,
            )
        )
        axis.text(0.09, y, label, fontsize=10, ha="left")
        axis.text(0.52, y, f"{part['people']:,.0f}", fontsize=10, ha="right")
        axis.text(
            0.64, y, share(part["people"], stats["people"]), fontsize=10, ha="right"
        )
        axis.text(0.86, y, f"{part['land_km2']:.1f}", fontsize=10, ha="right")
        axis.text(
            0.98, y, share(part["land_km2"], stats["land_km2"]), fontsize=10, ha="right"
        )
    y = 0.67 - len(parts) * 0.105
    axis.plot([0.03, 0.98], [y + 0.075, y + 0.075], color="#999999", lw=0.6)
    axis.text(0.09, y, "All", fontsize=10, ha="left")
    axis.text(0.52, y, f"{stats['people']:,.0f}", fontsize=10, ha="right")
    axis.text(0.86, y, f"{stats['land_km2']:.1f}", fontsize=10, ha="right")
    shares = ", ".join(
        f"{name} {100 * value:.1f}%"
        for name, value in stats["urban_share_of_people"].items()
        if value is not None
    )
    axis.text(
        0.03,
        0.05,
        f"Urban, share of people: {shares}.\n"
        "Land is pixels at least half land in GHS-LAND, at 100 m.",
        fontsize=8,
        color="#444444",
        va="bottom",
        wrap=True,
    )


def share(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def draw_views(
    figure: Figure, axes: list[list[Axes]], scene: Scene, height: float
) -> None:
    """Each classification's row, and the panels that compare the cuts."""
    rows, cols = int(scene.window.height), int(scene.window.width)
    for r, view in enumerate(scene.views, start=1):
        palette = np.full((256, 3), 1.0)
        for c in view.scheme.classes:
            palette[c.code] = colors.to_rgb(c.colour)
        axes[r][0].imshow(palette[view.codes], interpolation="nearest", aspect="auto")
        axes[r][0].set_title(
            f"{view.name} classes ({view.note})", loc="left", fontsize=11.5
        )
        legend(
            axes[r][0],
            [
                (c.label, c.colour)
                for c in view.scheme.classes
                if (view.codes == c.code).any()
            ],
        )
        axes[r][1].imshow(
            rgb(view.urban, scene.outline), interpolation="nearest", aspect="auto"
        )
        axes[r][1].set_title(
            f"{view.name}: urban under the default cut", loc="left", fontsize=11.5
        )
        legend(axes[r][1], cut_entries(scene.outline))
    first, third = scene.views[0], axes[1][2]
    third.set_title(
        f"{first.name}: urban under the calibrated cut", loc="left", fontsize=11.5
    )
    if first.calibrated is None:
        empty(third, "No calibrated cut for this classification")
    else:
        third.imshow(
            rgb(first.calibrated, scene.outline), interpolation="nearest", aspect="auto"
        )
        legend(third, cut_entries(scene.outline))
        if first.cut_line:
            place = third.get_position()
            figure.text(
                place.x0,
                place.y0 - 0.42 / height,
                first.cut_line,
                fontsize=8,
                color="#444444",
                va="top",
            )
    if len(scene.views) > 1:
        title, parts = comparison(scene)
        image = np.ones((rows, cols, 3))
        on_land = scene.land >= LAND_MIN
        for _, mask, colour in parts:
            image[mask & on_land] = colors.to_rgb(colour)
        axes[2][2].imshow(
            outlined(image, scene.outline), interpolation="nearest", aspect="auto"
        )
        second = IN_A_SENTENCE.get(scene.views[1].name, scene.views[1].name)
        axes[2][2].set_title(
            f"Urban under {first.name} against {second}, default cuts",
            loc="left",
            fontsize=11.5,
        )
        legend(
            axes[2][2],
            [(label, colour) for label, _, colour in parts] + [("Water", WATER)],
            ncol=5,
        )


def draw(scene: Scene, out_path: Path) -> dict[str, Any]:
    """Draw an area's figure, and return its statistics."""
    stats = statistics(scene)
    rows, cols = int(scene.window.height), int(scene.window.width)
    latitude = (scene.area.bounds[1] + scene.area.bounds[3]) / 2
    ground = 1 / math.cos(math.radians(latitude)) ** 2
    panel_height = PANEL_WIDTH * rows * ground / cols
    n_rows = 1 + len(scene.views)
    width = 2 * LEFT + 3 * PANEL_WIDTH + 2 * GAP
    height = TOP + n_rows * (HEAD + panel_height + BAND) + BOTTOM
    figure = plt.figure(figsize=(width, height))
    axes = [
        [
            figure.add_axes(
                (
                    (LEFT + c * (PANEL_WIDTH + GAP)) / width,
                    (height - TOP - (r + 1) * (HEAD + panel_height + BAND) + BAND)
                    / height,
                    PANEL_WIDTH / width,
                    panel_height / height,
                )
            )
            for c in range(3)
        ]
        for r in range(n_rows)
    ]
    draw_people(figure, axes[0][0], scene, height)
    draw_buildings(axes[0][1], scene)
    draw_table(axes[0][2], scene, stats)
    draw_views(figure, axes, scene, height)
    for row in axes:
        for axis in row:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("#999999")
    figure.text(
        LEFT / width, 1 - 0.42 / height, scene.area.title, fontsize=18, ha="left"
    )
    runs = ". ".join(f"{view.name}: run {view.version}" for view in scene.views)
    figure.text(
        LEFT / width,
        1 - 0.70 / height,
        f"Populace {scene.surface}. {runs}. Drawn with ground proportions.",
        fontsize=9.5,
        color="#444444",
        ha="left",
    )
    mkdir(out_path.parent, parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=DPI)
    plt.close(figure)
    out_path.with_suffix(".yaml").write_text(
        yaml.safe_dump(stats, sort_keys=False, allow_unicode=True)
    )
    return stats


@click.command()
@click.argument("versions", nargs=-1, required=True)
@click.option("--time-point", default="2025q1", show_default=True)
@click.option(
    "--cut",
    default="national_definitions",
    show_default=True,
    help="The calibrated cut to draw beside the first classification's default.",
)
@click.option(
    "--area", "areas", multiple=True, help="An area to draw; every area if none."
)
@click.option(
    "--box",
    "boxes",
    multiple=True,
    type=(str, float, float, float, float),
    help="An area of your own: NAME WEST SOUTH EAST NORTH, in degrees.",
)
@with_output_directory(puc.URBANICITY_ROOT)
def validate_aoi_panels(
    versions: tuple[str, ...],
    time_point: str,
    cut: str,
    areas: tuple[str, ...],
    boxes: tuple[tuple[str, float, float, float, float], ...],
    output_dir: str,
) -> None:
    """Draw panels of fixed areas for one or two classifications."""
    if len(versions) > 2:  # noqa: PLR2004
        msg = "The panels compare at most two classifications."
        raise click.BadParameter(msg)
    if unknown := set(areas) - set(AREAS):
        msg = f"Unknown areas {sorted(unknown)}. Choose from {list(AREAS)}."
        raise click.BadParameter(msg)
    chosen = {name: AREAS[name] for name in areas}
    for name, west, south, east, north in boxes:
        chosen[name] = Area(name.replace("_", " "), (west, south, east, north))
    data = UrbanicityData(output_dir)
    out_dir = (
        data.classification_root(versions[0]) / "validation" / "aoi_panels" / time_point
    )
    for name, area in (chosen or AREAS).items():
        scene = scene_of(data, list(versions), name, area, time_point, cut)
        path = out_dir / f"{name}.png"
        draw(scene, path)
        print(path)
