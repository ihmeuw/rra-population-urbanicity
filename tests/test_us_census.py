from pathlib import Path

import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from rra_population_urbanicity import admin
from rra_population_urbanicity import constants as puc
from rra_population_urbanicity.classifiers.degurba import scheme
from rra_population_urbanicity.cli import purun
from rra_population_urbanicity.data import UrbanicityData
from rra_population_urbanicity.validate import us_census

VERSION = "2026_01_01.001"


def census_table(path: Path, sheet_name: str, usecols: list[str]) -> pd.DataFrame:
    """The Census's county table, as pandas would read it from the workbook.

    King has the table's footnote mark, and Virginia has a Richmond County
    and a city of Richmond under one name, told apart by the city's code.
    """
    assert path.name == "2020_UA_COUNTY.xlsx"
    assert sheet_name == "2020_UA_COUNTY"
    return pd.DataFrame(
        {
            "STATE": [53, 53, 48, 48, 51, 51],
            "COUNTY": [33, 19, 201, 301, 159, 760],
            "STATE_NAME": [
                "Washington",
                "Washington",
                "Texas",
                "Texas",
                "Virginia",
                "Virginia",
            ],
            "COUNTY_NAME": [
                "King *",
                "Ferry",
                "Harris",
                "Loving",
                "Richmond",
                "Richmond",
            ],
            "POP_COU": [100, 10, 200, 1, 9, 230],
            "POP_URB": [90, 0, 190, 0, 0, 230],
        }
    )[usecols]


def test_names_are_compared_without_their_kind() -> None:
    assert us_census.name_key("Saint Louis County") == us_census.name_key("St. Louis")
    assert us_census.name_key("Doña Ana") == us_census.name_key("Dona Ana County")
    assert us_census.name_key("Lake & Peninsula Borough") == "lakeandpeninsula"
    assert us_census.name_key("Sainte Genevieve County") == "stegenevieve"
    assert us_census.name_key("Richmond City") != us_census.name_key("Richmond County")


@pytest.fixture
def census_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """King and Ferry counties in Washington, Harris in Texas, Kalawao in Hawaii."""
    model_root = tmp_path / "population-model"
    monkeypatch.setattr(puc, "POPULATION_MODEL_ROOT", model_root)
    admin.admin_inputs().mkdir(parents=True)
    pd.DataFrame(
        {
            "location_id": [102, 600, 601, 602, 610, 611, 620, 621, 700, 701, 702],
            "parent_id": [1, 102, 600, 600, 102, 610, 102, 620, 102, 700, 700],
            "location_name": [
                "United States",
                "Washington",
                "King County",
                "Ferry County",
                "Hawaii",
                "Kalawao County",
                "Texas",
                "Harris County",
                "Virginia",
                "Richmond County",
                "Richmond City",
            ],
            "ihme_loc_id": [
                "USA",
                *[
                    f"USA_{i}"
                    for i in (600, 601, 602, 610, 611, 620, 621, 700, 701, 702)
                ],
            ],
            "most_detailed": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1],
        }
    ).to_parquet(admin.admin_inputs() / "hierarchy_us.parquet")
    monkeypatch.setitem(
        admin.SHAPES,
        us_census.SHAPES,
        admin.ShapesVersion(units="us", countries=None, hierarchy="us"),
    )
    monkeypatch.setattr(pd, "read_excel", census_table)
    root = tmp_path / "output"
    data = UrbanicityData(root)
    version_root = data.classification_root(VERSION)
    table_path = version_root / "tabulations" / us_census.SHAPES / "2020q1.parquet"
    table_path.parent.mkdir(parents=True)
    scheme.DEGURBA_L2.to_yaml(version_root / "scheme.yaml")
    pd.DataFrame(
        {
            "location_id": [601, 601, 602, 611, 621, 621, 701, 702],
            "class_code": [30, 12, 12, 12, 30, 12, 12, 30],
            "population": [95.0, 5.0, 10.0, 1.0, 150.0, 50.0, 9.0, 230.0],
        }
    ).to_parquet(table_path)
    return root


def test_county_urban_shares_against_the_census(
    census_world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(us_census, "LARGE_COUNTY", 50)
    summary = us_census.compare(UrbanicityData(census_world), VERSION)
    assert summary["counties"] == {
        "matched": 5,
        "census_only": ["Loving, Texas"],
        "ours_only": ["Kalawao County, Hawaii"],
    }
    assert summary["national_urban_share"] == {
        "census": pytest.approx(510 / 549),
        "ours": pytest.approx(475 / 549),
    }
    assert summary["state_urban_share"]["Texas"] == [0.95, 0.75]
    gap = summary["county_gap_points"]
    assert gap["mean_absolute"] == pytest.approx(4500 / 549)
    assert gap["people_within_5"] == pytest.approx(349 / 549)
    assert gap["people_within_20"] == 1.0
    assert gap["largest_in_large_counties"] == {
        "Harris, Texas": -20.0,
        "King, Washington": 5.0,
        "Richmond city, Virginia": 0.0,
    }
    out_dir = UrbanicityData(census_world).classification_root(VERSION) / "validation"
    table = pd.read_parquet(out_dir / "us_census" / "by_county.parquet")
    assert len(table) == 7
    stored = yaml.safe_load((out_dir / "us_census" / "summary.yaml").read_text())
    assert stored["time_point"] == "2020q1"


def test_us_census_command(census_world: Path) -> None:
    result = CliRunner().invoke(
        purun, ["validate", "us-census", VERSION, "-o", str(census_world)]
    )
    assert result.exit_code == 0, result.output
    assert result.output == (
        "United States: 86.5% urban against the Census's 92.9%; counties off by "
        "8.2 points on average, 64% of people within 10\n"
    )
