from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner
from rasterio.windows import Window
from shapely.geometry import box

from rra_population_urbanicity import admin
from rra_population_urbanicity.classifiers.degurba import scheme
from rra_population_urbanicity.classify import runner
from rra_population_urbanicity.cli import purun
from rra_population_urbanicity.cut import cuts
from rra_population_urbanicity.cut.specification import CalibratedCut, write_cut
from rra_population_urbanicity.data import UrbanicityData
from rra_population_urbanicity.inputs import blocks
from rra_population_urbanicity.inputs.blocks import MODEL_CRS
from rra_population_urbanicity.inputs.providers import obm
from rra_population_urbanicity.inputs.providers.model_grid import read_window
from rra_population_urbanicity.reference import us_census
from rra_population_urbanicity.specification import ClassificationSpecification
from rra_population_urbanicity.validate import aoi_panels
from tests.conftest import (
    TINY,
    frame_units,
    kernel_spec,
    write_model_raster,
    write_raster,
    write_units,
)

# The small frame, in degrees: 120 m west to 280 m east, 80 m north to 200 m south.
FRAME = aoi_panels.Area("The frame", (-0.0010, -0.0017, 0.0025, 0.0007))
TP = "2023q1"
USA, CAN = 100, 200


class FakeShapes:
    def ihme_loc_ids(self) -> pd.Series:
        return pd.Series({USA: "USA", CAN: "CAN"})


def unit_parents(shapes: Any) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "location_id": [11, 12, 21],
            "country_id": [USA, USA, CAN],
            "admin1_id": [11, 12, 21],
        }
    )


def degurba_version(root: Path) -> str:
    """A DEGURBA run on `tiny_1km`: the frame's north-west cell is an urban centre.

    Its calibrated cut keeps the south-west cell instead.
    """
    data = UrbanicityData(root)
    version = runner.reserve_version(data.classifications_root)
    spec = kernel_spec().model_dump()
    spec["method"] = {"name": "degurba_r2023a", "parameter_set": "populace_default"}
    spec["built"] = {
        "source": "microsoft_density",
        "building_version": "v8",
        "resolution": "40",
    }
    ClassificationSpecification.model_validate(spec).to_yaml(
        data.classification_root(version) / "specification.yaml"
    )
    scheme.DEGURBA_L2.to_yaml(data.classification_root(version) / "scheme.yaml")
    codes = np.full(TINY.shape, scheme.LOW_DENSITY_RURAL, dtype=np.uint8)
    codes[5, 5] = scheme.URBAN_CENTRE
    write_raster(data.class_raster_path(version, TP), codes, scheme.NODATA)
    cut_dir = cuts.cut_root(data, version, "national_definitions")
    cut_dir.mkdir(parents=True)
    write_cut(
        CalibratedCut(
            name="national_definitions",
            kind="calibrated",
            target="wup2025_national_definitions",
            countries="raking_gbd_2023",
            neighbourhood=3,
            minimum={},
            classification=version,
        ),
        cut_dir / "specification.yaml",
    )
    urban = np.zeros(TINY.shape, dtype=np.uint8)
    urban[6, 5] = 1
    write_raster(cut_dir / f"urban_{TP}.tif", urban, 255)
    pd.DataFrame(
        {
            "country_id": [USA],
            "iso3": ["USA"],
            "target": [0.5],
            "status": ["calibrated"],
            "split_class": [12],
            "threshold": [300.0],
        }
    ).to_parquet(cut_dir / f"countries_{TP}.parquet")
    return version


@pytest.fixture
def panel_world(
    kernel_world: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[UrbanicityData, str, str]:
    data = UrbanicityData(kernel_world)
    monkeypatch.setitem(admin.SHAPES, "raking_gbd_2023", FakeShapes())
    monkeypatch.setattr(admin, "unit_parents", unit_parents)
    write_units(data, frame_units(), "raking_gbd_2023")
    path = us_census.urban_areas_path(data)
    path.parent.mkdir(parents=True)
    gpd.GeoDataFrame(
        {"NAME20": ["Town"]}, geometry=[box(-120, -40, 40, 80)], crs=MODEL_CRS
    ).to_crs("EPSG:4269").to_file(path)
    # Open Building Map covers the first block: housing, with a shop at (1, 1).
    monkeypatch.setattr(obm, "OBM_ROOT", tmp_path / "obm")
    first = blocks.Block(0, 0)
    housing = np.full(first.shape, 0.3)
    shop = np.zeros(first.shape)
    shop[1, 1] = 0.9
    for name, values in [
        ("residential_mu_tagged", housing),
        ("commercial_inherited", shop),
        ("unknown", np.zeros(first.shape)),
    ]:
        write_model_raster(obm.path(first, name), values, first.transform)
    kernel = runner.run(kernel_spec(), data, None)
    return data, degurba_version(kernel_world), kernel


def parts(stats: dict[str, Any]) -> dict[str, float]:
    return {label: round(part["people"], 6) for label, part in stats["parts"].items()}


def test_two_methods_are_drawn_against_each_other(
    panel_world: tuple[UrbanicityData, str, str], tmp_path: Path
) -> None:
    data, degurba, kernel = panel_world
    scene = aoi_panels.scene_of(
        data, [degurba, kernel], "frame", FRAME, TP, "national_definitions"
    )
    assert (scene.window.col_off, scene.window.row_off) == (0, 0)
    assert scene.country == "USA"
    assert scene.outline is not None
    assert scene.surface == "2026_10_02.001"
    stats = aoi_panels.draw(scene, tmp_path / "frame.png")
    assert (tmp_path / "frame.png").stat().st_size > 0
    # The urban centre's six pixels hold 105 people, urban under both; the
    # kernel also makes the rest of the dense west urban; the sparse east is
    # urban under neither.
    assert parts(stats) == {
        "Both": 105.0,
        "DEGURBA only": 0.0,
        "Kernel only": 29.0,
        "Neither": 2.9,
    }
    assert stats["people"] == pytest.approx(136.9)
    shares = stats["urban_share_of_people"]
    assert shares["DEGURBA, calibrated"] == pytest.approx(15 / 136.9)
    housing = stats["outside_the_default_cut"]["DEGURBA"]["footprint_km2"]
    # Ten pixels of the first block are outside the urban centre, 30% housing.
    assert housing["Residential or mixed"] == pytest.approx(0.3 * 10 * 0.0016, abs=5e-4)
    stored = yaml.safe_load((tmp_path / "frame.yaml").read_text())
    assert stored["country"] == "USA"


def test_one_method_compares_its_two_cuts(
    panel_world: tuple[UrbanicityData, str, str], tmp_path: Path
) -> None:
    data, degurba, _ = panel_world
    scene = aoi_panels.scene_of(
        data, [degurba], "frame", FRAME, TP, "national_definitions"
    )
    assert scene.views[0].cut_line == (
        "USA: target 50.0% urban. The low density rural class is split\n"
        "at 300 people per km² of land in the 3 × 3 cells around a cell."  # noqa: RUF001
    )
    stats = aoi_panels.draw(scene, tmp_path / "frame.png")
    # The calibrated cut keeps the south-west cell's 15 pixels instead.
    assert parts(stats) == {
        "Both": 0.0,
        "Default only": 105.0,
        "Calibrated only": 15.0,
        "Neither": 16.9,
    }


def test_a_method_with_no_calibrated_cut_and_no_buildings(
    panel_world: tuple[UrbanicityData, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, _, kernel = panel_world
    monkeypatch.setattr(obm, "OBM_ROOT", tmp_path / "nowhere")
    scene = aoi_panels.scene_of(
        data, [kernel], "frame", FRAME, TP, "national_definitions"
    )
    assert scene.views[0].calibrated is None
    assert scene.density is None
    stats = aoi_panels.draw(scene, tmp_path / "frame.png")
    assert parts(stats) == {"Urban": 134.0, "Not urban": 2.9}
    assert "footprint_km2" not in stats["outside_the_default_cut"]["Kernel"]


def test_the_command_takes_areas_of_its_own(
    panel_world: tuple[UrbanicityData, str, str],
) -> None:
    data, degurba, kernel = panel_world
    west, south, east, north = FRAME.bounds
    result = CliRunner().invoke(
        purun,
        [
            "validate",
            "aoi-panels",
            degurba,
            kernel,
            "--time-point",
            TP,
            "--box",
            "my_frame",
            *(str(v) for v in (west, south, east, north)),
            "-o",
            str(data.root),
        ],
    )
    assert result.exit_code == 0, result.output
    out_dir = data.classification_root(degurba) / "validation" / "aoi_panels" / TP
    assert (out_dir / "my_frame.png").exists()
    assert (out_dir / "my_frame.yaml").exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["a", "b", "c"], "at most two classifications"),
        (["a", "--area", "atlantis"], "Unknown areas ['atlantis']"),
    ],
)
def test_the_command_refuses(
    kernel_world: Path, arguments: list[str], message: str
) -> None:
    result = CliRunner().invoke(
        purun, ["validate", "aoi-panels", *arguments, "-o", str(kernel_world)]
    )
    assert result.exit_code == 2
    assert message in result.output


def test_the_panels_need_a_populace_classification(
    panel_world: tuple[UrbanicityData, str, str],
) -> None:
    data, degurba, _ = panel_world
    path = data.classification_root(degurba) / "specification.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["population"] = {"source": "ghs_pop", "release": "r2023a"}
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="need a classification of the Populace"):
        aoi_panels.scene_of(data, [degurba], "frame", FRAME, TP, None)


@pytest.mark.parametrize(
    ("status", "line"),
    [
        ("short", "USA: target 50.0% urban. The urban centre class is kept whole:"),
        ("all_urban", "USA: target 50.0% urban. Every class is urban."),
        ("none_urban", "USA: target 50.0% urban. No class is urban."),
        ("no_target", "USA: no target; the default cut."),
        ("unreachable", "USA: target 50.0% urban."),
    ],
)
def test_the_line_under_a_calibrated_cut(status: str, line: str) -> None:
    row = pd.Series({"iso3": "USA", "target": 0.5, "status": status, "split_class": 30})
    assert aoi_panels.cut_line(row, scheme.DEGURBA_L2, 3).startswith(line)


def test_an_empty_area_has_no_main_country(
    panel_world: tuple[UrbanicityData, str, str],
) -> None:
    data, _, _ = panel_world
    window = Window(0, 0, 4, 4)
    people = np.zeros((4, 4), dtype=np.float32)
    assert aoi_panels.main_country(data, window, people) is None


def test_a_window_is_put_together_from_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_frame: None
) -> None:
    # Blocks (0, 0) and (2, 1) have rasters; the window spans all six blocks
    # and a pixel beyond the grid's west edge.
    for block, value in [(blocks.Block(0, 0), 1.0), (blocks.Block(2, 1), 2.0)]:
        write_model_raster(
            tmp_path / f"{block.key}.tif", np.full(block.shape, value), block.transform
        )
    values = read_window(
        lambda block: tmp_path / f"{block.key}.tif",
        Window(-1, 0, blocks.WIDTH + 1, blocks.HEIGHT),
        fill=-1.0,
    )
    assert values.shape == (blocks.HEIGHT, blocks.WIDTH + 1)
    assert values[0, 0] == -1.0  # beyond the grid
    assert (values[:4, 1:5] == 1.0).all()
    assert (values[4:, 9:] == 2.0).all()
    assert values[0, 6] == -1.0  # block (1, 0) has no raster
    density = np.zeros((len(obm.PARENTS), 1, 2), dtype=np.float32)
    density[2, 0, 1] = 0.5
    assert obm.main_type(density).tolist() == [[obm.NONE, 2]]


def test_an_area_beyond_every_urban_area_has_no_outline(
    panel_world: tuple[UrbanicityData, str, str],
) -> None:
    data, _, _ = panel_world
    outline = aoi_panels.urban_area_outlines(data, Window(100, 100, 4, 4))
    assert not outline.any()
