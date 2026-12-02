"""A cut's specification: which people a classification's classes make urban.

A cut is not part of a classification. It is applied to one, so several cuts
can be made of one classification without classifying again.

- A fixed cut counts a set of classes as urban. The scheme's own default cut
  is one, used under the name `default` without a specification.
- A calibrated cut is solved for each country, so that the country's urban
  share meets a target. On an ordered scheme it walks the classes from most
  to least urban to the class where the target falls, and splits that class
  by ranking its cells by the people over land in the square of cells around
  each, keeping cells from the top. Kept cells form pieces with the cells of
  the classes above, by the split class's own contiguity, and kept cells in
  pieces with fewer people than the split class's minimum are dropped.
"""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    RootModel,
    field_validator,
)


class _Cut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    # The classification the cut is made of; set when it is run.
    classification: str | None = None


class FixedCut(_Cut):
    """A set of classes counted as urban."""

    kind: Literal["fixed"]
    urban: list[str] = Field(min_length=1)


class CalibratedCut(_Cut):
    """A cut solved for each country to meet a target urban share."""

    kind: Literal["calibrated"]
    # Each country's urban share under its own definition, from WUP 2025, for
    # 1 January of the time point's year. RT's revision may replace it.
    target: Literal["wup2025_national_definitions"]
    # The countries solved for: those of the units Populace is raked to.
    countries: Literal["raking_gbd_2023"]
    # The ranking: people over land in the square of this many cells a side.
    neighbourhood: int = Field(ge=1)
    # The fewest people a piece of kept cells needs, by the class being split.
    # A class not listed has no minimum.
    minimum: dict[str, NonNegativeFloat]

    @field_validator("neighbourhood")
    @classmethod
    def odd(cls, neighbourhood: int) -> int:
        if neighbourhood % 2 == 0:
            msg = f"The neighbourhood must have a middle cell, not {neighbourhood} a side."
            raise ValueError(msg)
        return neighbourhood


type Cut = FixedCut | CalibratedCut


class _AnyCut(
    RootModel[Annotated[FixedCut | CalibratedCut, Field(discriminator="kind")]]
):
    pass


def read_cut(path: str | Path) -> Cut:
    return _AnyCut.model_validate(yaml.safe_load(Path(path).read_text())).root


def write_cut(cut: Cut, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cut.model_dump(mode="json"), sort_keys=False))
