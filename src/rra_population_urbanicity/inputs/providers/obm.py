"""Building types from Open Building Map, as rra-population-model's covariate.

For each block of the model grid, the share of each 40 m pixel that the
footprints of each parent building type cover, split by where the label came
from (the footprint's own tag, or one inherited), and the footprints with no
label. About three in five blocks have the covariate.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
from rasterio.windows import Window

from rra_population_urbanicity import constants as puc
from rra_population_urbanicity.inputs.blocks import Block
from rra_population_urbanicity.inputs.providers.model_grid import blocks_in, read_window

OBM_ROOT = (
    puc.RRA_ROOT
    / "pub"
    / "population"
    / "data"
    / "02-processed-data"
    / "covariates"
    / "open_building_map"
)
VERSION = "2025-04-04"
# The parent types, as the model names them, with a label and a colour each.
PARENTS = {
    "residential_mu": ("Residential or mixed", "#4C78A8"),
    "commercial": ("Commercial", "#F58518"),
    "industrial": ("Industrial", "#7B3294"),
    "agriculture": ("Agriculture", "#54A24B"),
    "government": ("Government", "#9D755D"),
    "education": ("Education", "#EECA3B"),
    "assembly": ("Assembly", "#FF9DA6"),
    "unknown": ("Unknown", "#B8B8B8"),
}
LABEL_SOURCES = ("tagged", "inherited")
NONE = 255

type Float32Array = npt.NDArray[np.float32]


def path(block: Block, name: str) -> Path:
    return OBM_ROOT / VERSION / "40m" / block.key / f"{name}_density.tif"


def layer(name: str) -> Callable[[Block], Path]:
    """Where one layer of the covariate is kept, by block."""
    return lambda block: path(block, name)


def densities(window: Window) -> Float32Array:
    """Each parent type's footprint share of each pixel: (type, row, column)."""
    layers = []
    for parent in PARENTS:
        names = (
            [parent]
            if parent == "unknown"
            else [f"{parent}_{s}" for s in LABEL_SOURCES]
        )
        total = np.zeros((int(window.height), int(window.width)), dtype=np.float32)
        for name in names:
            total += read_window(layer(name), window, fill=0.0)
        layers.append(total)
    return np.stack(layers)


def covered(window: Window) -> bool:
    """Whether any block the window touches has the covariate."""
    return any(path(block, "unknown").exists() for block in blocks_in(window))


def main_type(density: Float32Array) -> npt.NDArray[np.uint8]:
    """The position in PARENTS of each pixel's main type, or NONE with no footprint."""
    main: npt.NDArray[np.uint8] = np.where(
        density.sum(axis=0) > 0, density.argmax(axis=0), NONE
    ).astype(np.uint8)
    return main
