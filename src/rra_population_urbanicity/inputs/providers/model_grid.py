"""Reading a block of a raster on the Populace model grid, or a window of rasters stored by block."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import rasterio
from rasterio import windows
from rasterio.windows import Window

from rra_population_urbanicity.inputs import blocks
from rra_population_urbanicity.inputs.blocks import MODEL_CRS, Block

type Float32Array = npt.NDArray[np.float32]


def read_block(path: Path, block: Block, window: Window) -> Float32Array:
    """Read a block from a window of a raster on the model grid, with no data as 0.

    Raises if the window is not where the block is on the model grid.
    """
    # Skip GDAL's listing of the file's directory, which can hold thousands of
    # tiles, when it looks for sidecar files.
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
        rasterio.open(path) as src,
    ):
        if src.crs != MODEL_CRS or not windows.transform(
            window, src.transform
        ).almost_equals(block.transform):
            msg = f"{path} does not hold block {block.key} where expected."
            raise ValueError(msg)
        values: Float32Array = src.read(1, window=window).astype(np.float32, copy=False)
    if values.shape != block.shape:
        msg = f"{path} holds {values.shape} pixels of block {block.key}, not {block.shape}."
        raise ValueError(msg)
    np.copyto(values, np.float32(0.0), where=np.isnan(values))
    return values


def read_window(
    path_of: Callable[[Block], Path], window: Window, fill: float = np.nan
) -> Float32Array:
    """A window of the model grid, put together from rasters stored by block.

    `path_of` gives the raster holding a block. Blocks with no raster, and
    pixels beyond the grid, are `fill`.
    """
    result = np.full((int(window.height), int(window.width)), fill, dtype=np.float32)
    for block in blocks_in(window):
        path = path_of(block)
        if not path.exists():
            continue
        part = windows.intersection(window, block.window)
        local = Window(
            part.col_off - block.window.col_off,
            part.row_off - block.window.row_off,
            part.width,
            part.height,
        )
        whole = Window(0, 0, block.shape[1], block.shape[0])
        values = read_block(path, block, whole)[local.toslices()]
        target = Window(
            part.col_off - window.col_off,
            part.row_off - window.row_off,
            part.width,
            part.height,
        )
        result[target.toslices()] = values
    return result


def blocks_in(window: Window) -> list[Block]:
    """The blocks of the model grid a window touches."""
    size = blocks.BLOCK_PIXELS
    first_x = max(int(window.col_off) // size, 0)
    last_x = min(
        (int(window.col_off) + int(window.width) - 1) // size, blocks.N_BLOCK_COLS - 1
    )
    first_y = max(int(window.row_off) // size, 0)
    last_y = min(
        (int(window.row_off) + int(window.height) - 1) // size, blocks.N_BLOCK_ROWS - 1
    )
    return [
        Block(x, y)
        for y in range(first_y, last_y + 1)
        for x in range(first_x, last_x + 1)
    ]
