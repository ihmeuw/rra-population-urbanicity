"""A first report: the validation's stored summaries and the area panels, in one document.

It computes nothing. It reads what the diagnostics wrote for a Populace
classification and the classifications it is compared with, and lays it out
in the order of the first report:
1. our rules on WUP's own population grid, against GHSL's classes;
2. the share of people in cities, against WUP 2025, by country;
3. the urban share against national definitions, under each cut;
4. urban centres, against GHS-UCDB's and WUP's;
5. the United States, against the Census;
6. the calibrated cut, by country;
7. the area panels.
A section whose summaries are missing says so.

Written to classifications/<version>/validation/report/report.md. The panels
are referenced where `validate aoi-panels` wrote them, beside it.
"""

import datetime
import re
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import click
import pandas as pd
import yaml
from rra_tools.cli_tools import with_output_directory
from rra_tools.shell_tools import mkdir

from rra_population_urbanicity import constants as puc
from rra_population_urbanicity.classifiers.base import ClassScheme
from rra_population_urbanicity.cut import cuts
from rra_population_urbanicity.data import UrbanicityData
from rra_population_urbanicity.validate.aoi_panels import AREAS

REFERENCES = {"ghs_ucdb_r2024a": "GHS-UCDB R2024A", "ghs_wup_r2025a": "WUP 2025's"}
LARGEST = 5
TOP_COUNTRIES = 30
MILLION = 1e6
NOT_RUN = "_Not run: no stored summary._"
# A cell of figures: digits with their separators, signs and units.
NUMERIC = re.compile(r"^[\d,.%+\-/ ]+$")

type Lines = list[str]


def load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    loaded: dict[str, Any] = yaml.safe_load(path.read_text())
    return loaded


def table(header: list[str], rows: list[list[str]]) -> Lines:
    """A Markdown table, its columns of figures aligned right."""
    figures = [all(NUMERIC.match(row[i]) for row in rows) for i in range(len(header))]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---:" if f else "---" for f in figures) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return [*lines, ""]


def pct(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{100 * value:.{digits}f}%"


def points(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


class Report:
    """The classifications a report covers, and where their summaries are."""

    def __init__(
        self,
        data: UrbanicityData,
        version: str,
        time_point: str,
        cut: str,
        others: dict[str, str | None],
    ) -> None:
        self.data = data
        self.version = version
        self.time_point = time_point
        self.cut = cut
        self.kernel = others.get("kernel")
        self.wup_baseline = others.get("wup_baseline")
        self.ghs_pop = others.get("ghs_pop")

    def validation(self, version: str, *parts: str, cut: str = cuts.DEFAULT) -> Path:
        return cuts.output_root(self.data, version, cut) / "validation" / Path(*parts)

    def compared(self) -> list[tuple[str, str]]:
        """The classifications compared with WUP and GHSL, labelled, in order."""
        named = [
            ("Our rules on GHS-WUP-POP", self.wup_baseline),
            ("Our rules on GHS-POP R2023A", self.ghs_pop),
            ("Populace", self.version),
        ]
        return [(label, version) for label, version in named if version]

    def header(self) -> Lines:
        runs = [f"Populace classification `{self.version}`"]
        if self.kernel:
            runs.append(f"kernel `{self.kernel}`")
        if self.wup_baseline:
            runs.append(f"our rules on GHS-WUP-POP `{self.wup_baseline}`")
        if self.ghs_pop:
            runs.append(f"our rules on GHS-POP `{self.ghs_pop}`")
        today = datetime.datetime.now(tz=datetime.UTC).astimezone().date().isoformat()
        return [
            "# Urbanicity: a first report",
            "",
            f"Time point {self.time_point} unless a table says otherwise. "
            f"Runs: {', '.join(runs)}; calibrated cut `{self.cut}`. "
            f"Written {today} by rra-population-urbanicity "
            f"{package_version('rra-population-urbanicity')} from the stored summaries.",
            "",
        ]

    def wup_grid(self) -> Lines:
        lines = ["## 1. Our rules on WUP's own population grid", ""]
        summary = (
            load(
                self.validation(
                    self.wup_baseline,
                    "ghs_smod_reproduction",
                    "wup_r2025a",
                    "summary.yaml",
                )
            )
            if self.wup_baseline
            else None
        )
        if summary is None:
            return [*lines, NOT_RUN, ""]
        lines += [
            "GHS-WUP-DEGURBA is GHSL's own classification of GHS-WUP-POP, the grid behind "
            "WUP 2025's figures. Our rules applied to the same grid, against it, cell by cell "
            "over the cells with people or land:",
            "",
        ]
        rows = []
        for tp, result in summary["time_points"].items():
            subset = result["populated_or_land"]
            centres = result["urban_centres"]
            rows.append(
                [
                    tp,
                    pct(subset["agreement"], 3),
                    pct(subset["population_agreement"], 3),
                    f"{centres['ours']:,} / {centres['reference']:,}",
                ]
            )
        return lines + table(
            [
                "Time point",
                "Cells that agree",
                "People in agreeing cells",
                "Urban centres, ours / GHSL's",
            ],
            rows,
        )

    def cities(self) -> Lines:
        lines = ["## 2. The share of people in cities, against WUP 2025", ""]
        rows, main = [], None
        for label, version in self.compared():
            summary = load(self.validation(version, "wup2025_shares", "summary.yaml"))
            result = (summary or {}).get("time_points", {}).get(self.time_point)
            if result is None:
                continue
            city = result["gaps_by_country"]["city"]
            shares = result["world_group_shares"]["population"]
            rows.append(
                [
                    label,
                    points(city["ours_vs_wup"]["median_absolute_gap"]),
                    points(city["ours_vs_ghsl"]["median_absolute_gap"]),
                    " / ".join(pct(shares[g]) for g in ("city", "town", "rural")),
                ]
            )
            if version == self.version:
                main = result
        if not rows or main is None:
            return [*lines, NOT_RUN, ""]
        wup = main["world_group_shares"]["wup_population"]
        countries = main["gaps_by_country"]["city"]["ours_vs_wup"]["countries"]
        lines += [
            f"The median gap by country, in points, over the {countries} countries of "
            f"5 M people or more; and the world's shares in cities, towns and rural areas. "
            f"WUP's own: {' / '.join(pct(wup[g]) for g in ('city', 'town', 'rural'))}.",
            "",
        ]
        lines += table(
            [
                "Classification",
                "Against WUP's table",
                "Against GHSL's classes",
                "City / town / rural",
            ],
            rows,
        )
        largest = main["gaps_by_country"]["city"]["ours_vs_wup"]["largest"]
        named = ", ".join(f"{k} {v:+.1f}" for k, v in list(largest.items())[:LARGEST])
        return [*lines, f"Populace's largest gaps, in points: {named}.", ""]

    def national(self) -> Lines:
        lines = ["## 3. The urban share against national definitions", ""]
        runs = [
            ("DEGURBA, default cut", self.version, cuts.DEFAULT),
            ("Kernel, default cut", self.kernel, cuts.DEFAULT),
            ("DEGURBA, calibrated cut", self.version, self.cut),
        ]
        rows = []
        for label, version, cut in runs:
            if not version:
                continue
            summary = load(
                self.validation(
                    version, "national_definition_gap", "summary.yaml", cut=cut
                )
            )
            result = (summary or {}).get("time_points", {}).get(self.time_point)
            if result is None:
                continue
            gap = result["gap_by_country"]
            rows.append(
                [
                    label,
                    pct(result["world_urban_share"]),
                    pct(result["wup_world_urban_share"]),
                    points(gap["median_absolute_gap"], 1),
                    str(gap["countries"]),
                ]
            )
        if not rows:
            return [*lines, NOT_RUN, ""]
        lines += [
            "WUP 2025's urban share under each country's own definition, for 1 January. "
            "The calibrated cut is solved to meet it, so its gap is a check.",
            "",
        ]
        return lines + table(
            [
                "Cut",
                "World, urban",
                "National definitions",
                "Median gap, points",
                "Countries",
            ],
            rows,
        )

    def centres(self) -> Lines:
        lines = ["## 4. Urban centres", ""]
        rows = []
        for label, version in self.compared():
            for reference, name in REFERENCES.items():
                summary = load(
                    self.validation(version, "settlements", reference, "summary.yaml")
                )
                if summary is None:
                    continue
                ratio = summary["ratio"]
                rows.append(
                    [
                        label,
                        name,
                        f"{summary['reference_matched']:,} of {summary['reference_centres']:,}",
                        f"{summary['mutual_pairs']:,}",
                        points(ratio.get("median")),
                        pct(ratio.get("share_close"), 0),
                    ]
                )
        if not rows:
            return [*lines, NOT_RUN, ""]
        lines += [
            "Each reference centre is matched with the one of ours holding most of its people; "
            "a pair matched both ways is mutual. The ratio is our centre's population over "
            "the reference's, for mutual pairs.",
            "",
        ]
        return lines + table(
            [
                "Classification",
                "Reference centres",
                "Matched",
                "Mutual",
                "Median ratio",
                "Within 25%",
            ],
            rows,
        )

    def united_states(self) -> Lines:
        lines = ["## 5. The United States, against the 2020 Census", ""]
        runs = [
            ("DEGURBA, default cut", self.version, cuts.DEFAULT),
            ("Kernel, default cut", self.kernel, cuts.DEFAULT),
            ("DEGURBA, calibrated cut", self.version, self.cut),
        ]
        rows = []
        for label, version, cut in runs:
            if not version:
                continue
            summary = load(
                self.validation(version, "us_census", "summary.yaml", cut=cut)
            )
            if summary is None:
                continue
            national = summary["national_urban_share"]
            gap = summary["county_gap_points"]
            rows.append(
                [
                    label,
                    pct(national["ours"]),
                    pct(national["census"]),
                    points(gap["mean_absolute"], 1),
                    pct(gap["people_within_10"], 0),
                ]
            )
        if not rows:
            return [*lines, NOT_RUN, ""]
        lines += [
            "Urban shares in 2020, by county, against the Census's own counts. The county gap "
            "is weighted by the Census's people.",
            "",
        ]
        return lines + table(
            ["Cut", "Urban", "Census", "County gap, points", "People within 10 points"],
            rows,
        )

    def calibrated(self) -> Lines:
        lines = ["## 6. The calibrated cut, by country", ""]
        path = (
            cuts.cut_root(self.data, self.version, self.cut)
            / f"countries_{self.time_point}.parquet"
        )
        if not path.exists():
            return [*lines, NOT_RUN, ""]
        countries = pd.read_parquet(path)
        scheme = ClassScheme.from_yaml(
            self.data.classification_root(self.version) / "scheme.yaml"
        )
        labels = {c.code: c.label for c in scheme.classes}
        statuses = ", ".join(
            f"{n} {s.replace('_', ' ')}"
            for s, n in countries["status"].value_counts().items()
        )
        solved = countries[countries["status"].isin(["calibrated", "short"])]
        gap = ((solved["urban_share"] - solved["target"]).abs() * 100).median()
        lines += [
            f"Countries: {statuses}. The median country is {gap:.3f} points from its target. "
            f"The {TOP_COUNTRIES} with most people; all are in `{path.name}` beside the cut.",
            "",
        ]
        rows = []
        for row in (
            countries.sort_values("population", ascending=False)
            .head(TOP_COUNTRIES)
            .itertuples()
        ):
            split = (
                labels.get(int(row.split_class)) if pd.notna(row.split_class) else "-"
            )
            threshold = (
                f"{row.threshold:,.0f}"
                if pd.notna(row.threshold) and row.threshold != float("inf")
                else "-"
            )
            rows.append(
                [
                    str(row.iso3),
                    f"{row.population / MILLION:,.1f}",
                    pct(row.target),
                    pct(row.urban_share),
                    str(split),
                    threshold,
                    f"{row.pieces_kept:,} / {row.pieces_dropped:,}",
                    f"{row.people_dropped / MILLION:.2f}",
                ]
            )
        return lines + table(
            [
                "Country",
                "People, M",
                "Target",
                "Reached",
                "Split class",
                "Threshold, per km²",
                "Pieces kept / dropped",
                "People dropped, M",
            ],
            rows,
        )

    def areas(self, out_dir: Path) -> Lines:
        lines = ["## 7. Areas", ""]
        panels = self.validation(self.version, "aoi_panels", self.time_point)
        order = list(AREAS)
        figures = sorted(
            panels.glob("*.png"),
            key=lambda f: (
                order.index(f.stem) if f.stem in order else len(order),
                f.stem,
            ),
        )
        if not figures:
            return [*lines, NOT_RUN, ""]
        for figure in figures:
            stats = load(figure.with_suffix(".yaml")) or {}
            shares = stats.get("urban_share_of_people", {})
            line = ", ".join(f"{k} {pct(v)}" for k, v in shares.items())
            relative = Path("..") / figure.relative_to(out_dir.parent)
            lines += [
                f"![{figure.stem}]({relative.as_posix()})",
                "",
                f"Urban, share of people: {line}.",
                "",
            ]
        return lines

    def write(self) -> Path:
        out_dir = self.validation(self.version, "report")
        mkdir(out_dir, parents=True, exist_ok=True)
        lines = (
            self.header()
            + self.wup_grid()
            + self.cities()
            + self.national()
            + self.centres()
            + self.united_states()
            + self.calibrated()
            + self.areas(out_dir)
        )
        path = out_dir / "report.md"
        path.write_text("\n".join(lines))
        return path


@click.command()
@click.argument("version")
@click.option("--kernel", help="A kernel classification of the same surface.")
@click.option("--wup-baseline", help="Our rules on GHS-WUP-POP.")
@click.option("--ghs-pop", help="Our rules on GHS-POP R2023A.")
@click.option("--cut", default="national_definitions", show_default=True)
@click.option("--time-point", default="2025q1", show_default=True)
@with_output_directory(puc.URBANICITY_ROOT)
def validate_report(
    version: str,
    kernel: str | None,
    wup_baseline: str | None,
    ghs_pop: str | None,
    cut: str,
    time_point: str,
    output_dir: str,
) -> None:
    """Write a first report from the stored summaries and panels."""
    report = Report(
        UrbanicityData(output_dir),
        version,
        time_point,
        cut,
        {"kernel": kernel, "wup_baseline": wup_baseline, "ghs_pop": ghs_pop},
    )
    print(report.write())
