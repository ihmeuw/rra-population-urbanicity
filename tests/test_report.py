from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from click.testing import CliRunner

from rra_population_urbanicity.classifiers.degurba import scheme
from rra_population_urbanicity.cli import purun
from rra_population_urbanicity.cut import cuts
from rra_population_urbanicity.data import UrbanicityData

POPULACE, KERNEL, BASELINE, GHS_POP = (
    "2026_01_01.001",
    "2026_01_01.002",
    "2026_01_01.003",
    "2026_01_01.004",
)
CUT = "national_definitions"
TP = "2025q1"


def write(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content))


def gaps(median: float) -> dict[str, Any]:
    return {"countries": 126, "median_absolute_gap": median, "largest": {"BLR": -39.7}}


def shares(city: float) -> dict[str, Any]:
    return {
        "time_points": {
            TP: {
                "world_group_shares": {
                    "population": {"city": city, "town": 0.36, "rural": 0.2},
                    "wup_population": {"city": 0.447, "town": 0.357, "rural": 0.196},
                },
                "gaps_by_country": {
                    "city": {"ours_vs_wup": gaps(4.41), "ours_vs_ghsl": gaps(4.46)}
                },
            }
        }
    }


def national(urban: float) -> dict[str, Any]:
    return {
        "time_points": {
            TP: {
                "world_urban_share": urban,
                "wup_world_urban_share": 0.577,
                "gap_by_country": gaps(12.8),
            }
        }
    }


def census(urban: float) -> dict[str, Any]:
    return {
        "national_urban_share": {"ours": urban, "census": 0.8},
        "county_gap_points": {"mean_absolute": 5.9, "people_within_10": 0.81},
    }


def build(root: Path) -> UrbanicityData:
    """Every summary the report reads, for four classifications and a cut."""
    data = UrbanicityData(root)
    validation = {
        v: data.classification_root(v) / "validation"
        for v in (POPULACE, KERNEL, BASELINE, GHS_POP)
    }
    cut_validation = cuts.cut_root(data, POPULACE, CUT) / "validation"
    write(
        validation[BASELINE] / "ghs_smod_reproduction" / "wup_r2025a" / "summary.yaml",
        {
            "time_points": {
                TP: {
                    "populated_or_land": {
                        "agreement": 0.99912,
                        "population_agreement": 0.99919,
                    },
                    "urban_centres": {"ours": 12078, "reference": 12032},
                }
            }
        },
    )
    for version, city in [(BASELINE, 0.448), (GHS_POP, 0.447), (POPULACE, 0.426)]:
        write(validation[version] / "wup2025_shares" / "summary.yaml", shares(city))
        for reference in ("ghs_ucdb_r2024a", "ghs_wup_r2025a"):
            write(
                validation[version] / "settlements" / reference / "summary.yaml",
                {
                    "reference_matched": 8793,
                    "reference_centres": 11422,
                    "mutual_pairs": 8047,
                    "ratio": {"median": 0.95, "share_close": 0.49},
                },
            )
    for directory, urban in [
        (validation[POPULACE], 0.795),
        (validation[KERNEL], 0.862),
        (cut_validation, 0.578),
    ]:
        write(directory / "national_definition_gap" / "summary.yaml", national(urban))
        write(directory / "us_census" / "summary.yaml", census(urban))
    scheme.DEGURBA_L2.to_yaml(data.classification_root(POPULACE) / "scheme.yaml")
    pd.DataFrame(
        {
            "iso3": ["IND", "USA", "SGP"],
            "population": [1.4e9, 3.4e8, 6e6],
            "target": [0.355, 0.802, 1.0],
            "urban_share": [0.355, 0.802, 1.0],
            "status": ["calibrated", "calibrated", "all_urban"],
            "split_class": [30, 12, None],
            "threshold": [1409.2, 319.3, None],
            "pieces_kept": [1517, 0, 0],
            "pieces_dropped": [247, 0, 0],
            "people_dropped": [4.71e6, 0.0, 0.0],
        }
    ).to_parquet(cuts.cut_root(data, POPULACE, CUT) / f"countries_{TP}.parquet")
    panels = validation[POPULACE] / "aoi_panels" / TP
    for area in ("zinder", "my_box", "west_seattle"):
        write(
            panels / f"{area}.yaml",
            {"urban_share_of_people": {"DEGURBA, default": 0.99}},
        )
        (panels / f"{area}.png").write_bytes(b"png")
    return data


def test_the_report_lays_out_every_summary(tmp_path: Path) -> None:
    data = build(tmp_path)
    result = CliRunner().invoke(
        purun,
        [
            "validate",
            "report",
            POPULACE,
            "--kernel",
            KERNEL,
            "--wup-baseline",
            BASELINE,
            "--ghs-pop",
            GHS_POP,
            "-o",
            str(data.root),
        ],
    )
    assert result.exit_code == 0, result.output
    text = (
        data.classification_root(POPULACE) / "validation" / "report" / "report.md"
    ).read_text()
    assert "| 2025q1 | 99.912% | 99.919% | 12,078 / 12,032 |" in text
    assert "|---|---:|---:|---:|" in text  # the time point is text
    assert "| Populace | 4.41 | 4.46 | 42.6% / 36.0% / 20.0% |" in text
    assert "Populace's largest gaps, in points: BLR -39.7." in text
    assert "| DEGURBA, calibrated cut | 57.8% | 57.7% | 12.8 | 126 |" in text
    assert "| Populace | WUP 2025's | 8,793 of 11,422 | 8,047 | 0.95 | 49% |" in text
    assert "| Kernel, default cut | 86.2% | 80.0% | 5.9 | 81% |" in text
    assert "Countries: 2 calibrated, 1 all urban." in text
    assert (
        "| IND | 1,400.0 | 35.5% | 35.5% | Urban centre | 1,409 | 1,517 / 247 | 4.71 |"
        in text
    )
    assert "| SGP | 6.0 | 100.0% | 100.0% | - | - | 0 / 0 | 0.00 |" in text
    # Areas follow the panels' own order, then the others.
    figures = [line for line in text.splitlines() if line.startswith("![")]
    assert figures == [
        "![west_seattle](../aoi_panels/2025q1/west_seattle.png)",
        "![zinder](../aoi_panels/2025q1/zinder.png)",
        "![my_box](../aoi_panels/2025q1/my_box.png)",
    ]


def test_missing_summaries_are_said_to_be_missing(tmp_path: Path) -> None:
    data = UrbanicityData(tmp_path)
    result = CliRunner().invoke(
        purun, ["validate", "report", POPULACE, "-o", str(data.root)]
    )
    assert result.exit_code == 0, result.output
    text = (
        data.classification_root(POPULACE) / "validation" / "report" / "report.md"
    ).read_text()
    assert text.count("_Not run: no stored summary._") == 7
