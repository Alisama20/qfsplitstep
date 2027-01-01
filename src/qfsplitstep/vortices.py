"""Vortices of a state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft
import scipy.ndimage
from numpy.typing import ArrayLike, NDArray

from qfsplitstep.grid import Grid

__all__ = ["Vortices", "find_vortices"]


@dataclass(frozen=True)
class Vortices:
    """Vortices found by :func:`find_vortices`.

    Attributes
    ----------
    positions
        One row with ``x`` and ``y`` for each vortex, from the centre outwards.
    signs
        1 for each vortex that turns anticlockwise, and -1 for the others.
    """

    positions: NDArray[np.float64]
    signs: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.signs)


def find_vortices(grid: Grid, psi: ArrayLike, *, edge: float = 0.1) -> Vortices:
    """Find the vortices of a state in two dimensions.

    The phase turns once around each vortex. This finds the cells of the grid
    where it does, and then the point where the state is zero, with the same
    precision as the state itself.

    Parameters
    ----------
    grid
        Grid of the state, with 2 axes. For a state in 3D, take a layer of it.
    psi
        State.
    edge
        Where the gas ends, as a fraction of its largest density. The vortices
        outside are not counted, because there is almost nothing there.
    """
    if grid.ndim != 2:
        raise ValueError(f"the vortices need a grid with 2 axes, got {grid.ndim}")
    if not 0 <= edge < 1:
        raise ValueError(f"edge must be between 0 and 1, got {edge}")
    state = grid.check(psi)
    phase = np.angle(state)

    def change(axis: int) -> NDArray[np.float64]:
        steps: NDArray[np.float64] = np.roll(phase, -1, axis) - phase
        return steps - 2 * np.pi * np.round(steps / (2 * np.pi))

    along_x, along_y = change(0), change(1)
    around = along_x + np.roll(along_y, -1, 0) - np.roll(along_x, -1, 1) - along_y
    turns = np.rint(around[:-1, :-1] / (2 * np.pi)).astype(np.int64)
    density = np.abs(state) ** 2
    # The vortices are holes in the gas, so the holes are filled first.
    gas = scipy.ndimage.binary_fill_holes(density > edge * density.max())
    i, j = np.nonzero((turns != 0) & gas[:-1, :-1])
    corner = np.array(
        [axis.ravel()[index] for axis, index in zip(grid.coordinates, (i, j), strict=True)]
    )
    half = np.array(grid.spacing)[:, None] / 2
    positions = corner + half

    # Newton on the series of plane waves, which gives the state between the points.
    spectrum = scipy.fft.fft2(state) / grid.size
    kx, ky = (k.ravel() for k in grid.wavenumbers)
    origin = [float(axis.min()) for axis in grid.coordinates]
    for _ in range(6):
        wave_x = np.exp(1j * np.outer(positions[0] - origin[0], kx))
        wave_y = np.exp(1j * np.outer(positions[1] - origin[1], ky))
        inner = wave_x @ spectrum
        value = np.sum(inner * wave_y, axis=1)
        slope_y = np.sum(inner * (1j * ky * wave_y), axis=1)
        slope_x = np.sum(((1j * kx * wave_x) @ spectrum) * wave_y, axis=1)
        area = (slope_x.conj() * slope_y).imag
        area = np.where(area == 0, np.inf, area)
        move = np.array([(slope_y.conj() * value).imag, -(slope_x.conj() * value).imag]) / area
        positions = np.clip(positions + move, corner - half, corner + 3 * half)
    order = np.argsort(np.hypot(*positions), kind="stable")
    return Vortices(positions.T[order], turns[i, j][order])
