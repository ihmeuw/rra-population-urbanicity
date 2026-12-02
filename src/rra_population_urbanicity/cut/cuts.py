"""A classification's cuts: where they are kept, and whom each makes urban by unit.

A cut other than the default lives in classifications/<version>/cuts/<name>/,
beside the classification it is made of. What the consumers of a cut write
under it (the RT deliverable, validation) goes in the cut's own directory;
under the default cut it goes in the classification's, as before cuts existed.
"""

from pathlib import Path

import pandas as pd

from rra_population_urbanicity.classifiers.base import ClassScheme
from rra_population_urbanicity.cut.specification import (
    CalibratedCut,
    Cut,
    FixedCut,
    read_cut,
)
from rra_population_urbanicity.data import UrbanicityData

# The cut named by a classification's scheme.
DEFAULT = "default"
COLUMNS = ["location_id", "population", "urban_population", "rural_population"]


def cut_root(data: UrbanicityData, version: str, name: str) -> Path:
    return data.classification_root(version) / "cuts" / name


def output_root(data: UrbanicityData, version: str, name: str) -> Path:
    """Where the consumers of a cut write: the cut's directory, or the classification's."""
    if name == DEFAULT:
        return data.classification_root(version)
    return cut_root(data, version, name)


def read(data: UrbanicityData, version: str, name: str) -> Cut:
    """A classification's cut by name. The default cut is the scheme's own."""
    if name == DEFAULT:
        scheme = ClassScheme.from_yaml(
            data.classification_root(version) / "scheme.yaml"
        )
        return FixedCut(
            name=DEFAULT, kind="fixed", urban=scheme.default_cut, classification=version
        )
    path = cut_root(data, version, name) / "specification.yaml"
    if not path.exists():
        msg = f"{version} has no cut named {name}. Make it with `purun cut run`."
        raise FileNotFoundError(msg)
    return read_cut(path)


def by_unit(
    data: UrbanicityData, version: str, name: str, shapes: str, time_point: str
) -> pd.DataFrame:
    """Each unit's people, and its urban and rural people, under a cut.

    People in cells the classification gives no class are counted in a unit's
    people and in neither part. Location 0 holds the people in no unit.
    """
    cut = read(data, version, name)
    if isinstance(cut, CalibratedCut):
        path = (
            cut_root(data, version, name)
            / "tabulations"
            / shapes
            / f"{time_point}.parquet"
        )
        return pd.read_parquet(path)[COLUMNS]
    root = data.classification_root(version)
    scheme = ClassScheme.from_yaml(root / "scheme.yaml")
    urban = [scheme.code(key) for key in cut.urban]
    classified = [c.code for c in scheme.classes]
    table = pd.read_parquet(root / "tabulations" / shapes / f"{time_point}.parquet")
    in_urban = table["class_code"].isin(urban)
    in_rural = table["class_code"].isin(classified) & ~in_urban
    people = table["population"]
    result = (
        table.assign(
            urban_population=people.where(in_urban, 0.0),
            rural_population=people.where(in_rural, 0.0),
        )
        .groupby("location_id", as_index=False)[COLUMNS[1:]]
        .sum()
    )
    return result[COLUMNS]
