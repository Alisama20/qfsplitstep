"""Real-time evolution with split-step Fourier methods."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.fft
from numpy.typing import ArrayLike, NDArray

from qfsplitstep.grid import Grid
from qfsplitstep.hamiltonian import Hamiltonian

__all__ = ["Evolution", "absorbing_layer", "evolve"]

# Fractions of the time step of each Strang step. Order 4 is Yoshida's triple jump.
_JUMP = 1 / (2 - 2 ** (1 / 3))
_COMPOSITIONS = {2: (1.0,), 4: (_JUMP, 1 - 2 * _JUMP, _JUMP)}


@dataclass(frozen=True)
class Evolution:
    """States saved by :func:`evolve`.

    Attributes
    ----------
    times
        Time of each saved state.
    states
        Saved states, with the time along the first axis.
    """

    times: NDArray[np.float64]
    states: NDArray[np.complex128]

    @property
    def final(self) -> NDArray[np.complex128]:
        """State at the last time."""
        state: NDArray[np.complex128] = self.states[-1]
        return state

    @property
    def density(self) -> NDArray[np.float64]:
        """Probability density of each saved state."""
        return np.abs(self.states) ** 2


def evolve(
    hamiltonian: Hamiltonian,
    psi: ArrayLike,
    dt: float,
    steps: int,
    *,
    order: int = 2,
    save_every: int | None = None,
    absorber: ArrayLike | None = None,
    start: float = 0.0,
) -> Evolution:
    r"""Evolve a state in real time.

    Each step applies half of the potential, the whole kinetic term in Fourier
    space and the other half of the potential (Strang splitting). The norm is
    conserved to rounding error for any ``dt``. With a rotation, the kinetic
    term and the rotation are done together and without any error.

    Parameters
    ----------
    hamiltonian
        System to evolve.
    psi
        Initial state. It is not normalised.
    dt
        Time step. A negative value evolves backwards. With interaction it
        should be below :attr:`Hamiltonian.longest_step`.
    steps
        Number of steps.
    order
        2 for Strang splitting, 4 for its fourth-order composition, which costs
        three times as much per step.
    save_every
        Save one state every this many steps, plus the initial one. By default
        only the initial and final states are saved.
    absorber
        Absorption rate :math:`W \ge 0` in energy units, which adds
        :math:`-iW` to the Hamiltonian. See :func:`absorbing_layer`.
    start
        Initial time, for time-dependent potentials.
    """
    if order not in _COMPOSITIONS:
        raise ValueError(f"order must be 2 or 4, got {order}")
    if not np.isfinite(dt) or dt == 0:
        raise ValueError(f"dt must be finite and not zero, got {dt}")
    if steps < 1:
        raise ValueError(f"steps must be 1 or more, got {steps}")
    interval = steps if save_every is None else save_every
    if interval < 1 or steps % interval:
        raise ValueError(f"save_every must divide the number of steps, got {interval} and {steps}")

    fractions = _COMPOSITIONS[order]
    longest = abs(dt) * max(map(abs, fractions))
    if hamiltonian.interaction and longest > 1.001 * hamiltonian.longest_step:
        warnings.warn(
            "noise can grow with this time step and this interaction; "
            f"use {hamiltonian.longest_step * abs(dt) / longest:.2g} or less",
            stacklevel=2,
        )
    if abs(hamiltonian.rotation) * longest >= 1:
        raise ValueError("the axes turn more than one radian in a step; use a smaller dt")
    grid, hbar = hamiltonian.grid, hamiltonian.hbar
    state = grid.check(psi)
    damping = None
    if absorber is not None:
        rate = np.asarray(absorber, dtype=np.float64)
        if rate.shape != grid.shape or not np.all(rate >= 0):
            raise ValueError("the absorber must have the shape of the grid and no negative values")
        if dt < 0:
            raise ValueError("an absorber cannot be used backwards in time")
        damping = np.exp(-rate * dt / (2 * hbar))

    drift = {c: _free_motion(hamiltonian, c * dt) for c in set(fractions)}
    static = not hamiltonian.time_dependent
    kicks: dict[float, NDArray[np.complex128]] = {}

    def kick(state: NDArray[np.complex128], fraction: float, t: float) -> None:
        """Apply the potential and the interaction for a fraction of the step."""
        if not static:
            state *= np.exp(-1j * hamiltonian.potential(t) * fraction * dt / hbar)
        else:
            if fraction not in kicks:
                kicks[fraction] = np.exp(-1j * hamiltonian.potential() * fraction * dt / hbar)
            state *= kicks[fraction]
        if hamiltonian.interaction:
            # |psi|^2 does not change during this substep, so the phase is exact.
            phase = hamiltonian.interaction * fraction * dt / hbar
            state *= np.exp(-1j * phase * np.abs(state) ** (2 * hamiltonian.power))

    saved = steps // interval + 1
    times = start + dt * interval * np.arange(saved)
    states = np.empty((saved, *grid.shape), dtype=np.complex128)
    states[0] = state
    # The second half of a kick and the first half of the next one are done together.
    owed = 0.0
    for step in range(steps):
        t = start + step * dt
        if damping is not None:
            state *= damping
        for c in fractions:
            kick(state, owed + c / 2, t)
            for axes, factor in drift[c]:
                state = scipy.fft.fftn(state, axes=axes, overwrite_x=True)
                state *= factor
                state = scipy.fft.ifftn(state, axes=axes, overwrite_x=True)
            t += c * dt
            owed = c / 2
        if damping is not None or (step + 1) % interval == 0:
            kick(state, owed, t)
            owed = 0.0
        if damping is not None:
            state *= damping
        if (step + 1) % interval == 0:
            states[(step + 1) // interval] = state
    return Evolution(times, states)


def _free_motion(
    hamiltonian: Hamiltonian, dt: float
) -> list[tuple[tuple[int, ...], NDArray[np.complex128]]]:
    """Factors that move a state without potential for a time ``dt``, and their axes.

    A rotation is three shears, and each shear is a product in Fourier space
    along one axis. The kinetic term fits in the same three products. They come
    from the motion of a free particle seen from axes that turn an angle
    ``turn``: the product of the three has to take its position and its velocity
    to the right ones.
    """
    grid = hamiltonian.grid
    if not hamiltonian.rotation:
        every = tuple(range(grid.ndim))
        return [(every, np.exp(-1j * hamiltonian.kinetic * dt / hamiltonian.hbar))]
    turn = hamiltonian.rotation * dt
    spread = hamiltonian.hbar * dt / hamiltonian.mass
    x, y = grid.coordinates[:2]
    kx, ky = grid.wavenumbers[:2]
    along_x = np.exp(-1j * (spread / (1 + np.cos(turn)) * kx**2 / 2 + np.tan(turn / 2) * y * kx))
    phase = spread * np.cos(turn) * ky**2 / 2 - np.sin(turn) * x * ky
    if grid.ndim == 3:
        phase = phase + spread * grid.wavenumbers[2] ** 2 / 2
    along_y = np.exp(-1j * phase)
    return [((0,), along_x), (tuple(range(1, grid.ndim)), along_y), ((0,), along_x)]


def absorbing_layer(
    grid: Grid,
    width: float,
    strength: float,
    *,
    axes: tuple[int, ...] | None = None,
) -> NDArray[np.float64]:
    """Absorption rate that grows as a cube from zero towards the edges.

    The grid is periodic, so a packet that leaves through one side comes back
    through the other. This layer removes it first.

    Parameters
    ----------
    grid
        Grid of the simulation.
    width
        Thickness of the layer at each end of an axis.
    strength
        Rate at the edge, in energy units. A good start is the kinetic energy
        of the packet. Too small a value lets part of it through, and too large
        a value reflects it.
    axes
        Axes with a layer. All of them by default.
    """
    chosen = tuple(range(grid.ndim)) if axes is None else axes
    if any(not 0 <= axis < grid.ndim for axis in chosen):
        raise ValueError(f"axes must be between 0 and {grid.ndim - 1}, got {axes}")
    if any(not 0 < width <= grid.lengths[axis] / 2 for axis in chosen):
        raise ValueError(f"width must be positive and at most half of the box, got {width}")
    if not (np.isfinite(strength) and strength >= 0):
        raise ValueError(f"strength must be finite and not negative, got {strength}")
    rate = np.zeros(grid.shape)
    for axis in chosen:
        depth = np.abs(grid.coordinates[axis]) - (grid.lengths[axis] / 2 - width)
        rate = rate + strength * np.clip(depth / width, 0, None) ** 3
    return rate
