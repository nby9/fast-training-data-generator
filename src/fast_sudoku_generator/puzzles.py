"""Turn completed grids into puzzles by blanking random cells.

Blank cells are stored as 0. Each grid gets exactly ``blanks`` blank cells, chosen
uniformly at random and independently per grid. The resulting puzzle always has at least
one solution (the grid it came from) but is not guaranteed to have only one.
"""

from __future__ import annotations

import numpy as np

CELLS = 81
BLANK = 0
# Mixed into the seed so blank positions come from a different random stream than the
# grids themselves: the same seed gives the same solutions with or without blanks.
_MASK_STREAM = 0x6D61736B  # "mask"


def mask_rng(seed: int | None) -> np.random.Generator:
    """Return the generator used to choose blank cells for a given run seed."""
    return np.random.default_rng(None if seed is None else [seed, _MASK_STREAM])


def validate_blanks(blanks: int) -> None:
    if not 0 <= blanks <= CELLS:
        raise ValueError(f"blanks must be between 0 and {CELLS}")


def mask_cells(grids: np.ndarray, blanks: int, rng: np.random.Generator) -> np.ndarray:
    """Return a copy of ``(N, 81)`` grids with ``blanks`` random cells per grid set to 0.

    Masking a batch in pieces gives the same result as masking it in one call, as long as
    the pieces are passed in order with the same generator.
    """
    validate_blanks(blanks)
    puzzles = np.array(grids, dtype=np.uint8, copy=True).reshape(-1, CELLS)
    if blanks == 0 or len(puzzles) == 0:
        return puzzles
    keys = rng.random((len(puzzles), CELLS))
    cells = np.argpartition(keys, blanks - 1, axis=1)[:, :blanks]
    puzzles[np.arange(len(puzzles))[:, None], cells] = BLANK
    return puzzles
