"""The Hamiltonian of one particle, or of a condensate, on a grid."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.fft
from numpy.typing import ArrayLike, NDArray

from qfsplitstep.grid import Grid

__all__ = ["Hamiltonian"]


class Hamiltonian:
    r"""Kinetic energy, external potential and contact interaction.

    .. math::

        H = -\frac{\hbar^2}{2m}\nabla^2 + V(\mathbf r, t) + g\,|\psi|^{2p}
            - \Omega L_z

    With ``interaction=0`` this is the linear Schrödinger equation. Any other
    value of ``g`` gives the Gross-Pitaevskii equation, with ``psi`` normalised
    to one.

    With ``rotation`` everything is seen from axes that turn with that angular
    velocity about z. So a potential that turns with them is static, and the
    state of lowest energy has vortices if they turn fast enough.

    Parameters
    ----------
    grid
        Grid on which the states live.
    potential
        A number, an array with the shape of the grid, or a function of the
        coordinates: ``lambda x: x**2 / 2`` in 1D, ``lambda x, y: ...`` in 2D.
        With ``time_dependent=True`` the function takes the time as its last
        argument.
    mass, hbar
        Units. The defaults give natural units.
    interaction
        Strength ``g`` of the contact interaction.
    power
        Power ``p`` of the density in the interaction. It is 1 for particles
        that collide in pairs. In a thick disc of gas, seen from above, it is
        2/3, and also in a gas of fermions with the strongest interaction. For
        bosons that cannot cross in one dimension it is 2.
    rotation
        Angular velocity of the axes about z, in radians per unit of time.
        Positive is anticlockwise. It needs 2 or 3 axes.
    time_dependent
        Whether the potential depends on time.
    """

    def __init__(
        self,
        grid: Grid,
        potential: ArrayLike | Callable[..., Any] = 0.0,
        *,
        mass: float = 1.0,
        hbar: float = 1.0,
        interaction: float = 0.0,
        power: float = 1.0,
        rotation: float = 0.0,
        time_dependent: bool = False,
    ) -> None:
        for name, value in (("mass", mass), ("hbar", hbar)):
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if not np.isfinite(interaction):
            raise ValueError(f"interaction must be finite, got {interaction}")
        if not (np.isfinite(power) and power > 0):
            raise ValueError(f"power must be finite and positive, got {power}")
        if not np.isfinite(rotation):
            raise ValueError(f"rotation must be finite, got {rotation}")
        if rotation and grid.ndim < 2:
            raise ValueError("a rotation needs a grid with 2 or 3 axes")
        if time_dependent and not callable(potential):
            raise TypeError("a time-dependent potential must be a function")
        self.grid = grid
        self.mass = float(mass)
        self.hbar = float(hbar)
        self.interaction = float(interaction)
        self.power = float(power)
        self.rotation = float(rotation)
        self.time_dependent = time_dependent
        self.kinetic: NDArray[np.float64] = self.hbar**2 * grid.k_squared / (2 * self.mass)
        self._potential = potential
        self._static = None if time_dependent else self._sample(0.0)

    def with_potential(
        self, potential: ArrayLike | Callable[..., Any], *, time_dependent: bool = False
    ) -> Hamiltonian:
        """Return the same system in another potential.

        ``gas.with_potential(0)`` is the gas when its trap is switched off.
        """
        return Hamiltonian(
            self.grid,
            potential,
            mass=self.mass,
            hbar=self.hbar,
            interaction=self.interaction,
            power=self.power,
            rotation=self.rotation,
            time_dependent=time_dependent,
        )

    def _sample(self, t: float) -> NDArray[np.float64]:
        values: Any = self._potential
        if callable(values):
            coordinates = self.grid.coordinates
            values = values(*coordinates, t) if self.time_dependent else values(*coordinates)
        values = np.asarray(values)
        if np.iscomplexobj(values):
            raise TypeError("the potential must be real; use an absorber to remove probability")
        try:
            sampled = np.array(np.broadcast_to(values, self.grid.shape), dtype=np.float64)
        except ValueError:
            raise ValueError(
                f"the potential has shape {values.shape} and the grid {self.grid.shape}"
            ) from None
        if not np.all(np.isfinite(sampled)):
            raise ValueError("the potential is not finite at every grid point")
        return sampled

    @property
    def longest_step(self) -> float:
        """Longest time step that is safe with interaction.

        Above it the phase of the fastest waves of the grid turns more than half
        a circle in a step. Then they can take energy from the state, and the
        noise grows until it destroys it. With order 4 use half of this value.

        With a rotation the waves are faster, because the gas moves against them
        when it is seen from the axes that turn. The limit counts the velocity
        at the edge of the box, so it is a little shorter than it has to be.
        """
        fastest = float(self.kinetic.max())
        if self.rotation:
            edge = abs(self.rotation) * min(self.grid.lengths[:2]) / 2
            fastest += self.hbar * edge * float(np.sqrt(self.grid.k_squared.max()))
        return float(np.pi * self.hbar / fastest)

    def potential(self, t: float = 0.0) -> NDArray[np.float64]:
        """External potential on the grid at time ``t``."""
        return self._sample(t) if self._static is None else self._static

    def _density(self, state: NDArray[np.complex128]) -> NDArray[np.float64]:
        """Density to the power of the interaction."""
        density: NDArray[np.float64] = np.abs(state) ** (2 * self.power)
        return density

    def apply(self, psi: ArrayLike, t: float = 0.0) -> NDArray[np.complex128]:
        """Return ``H psi``. The state must be normalised if there is interaction."""
        state = self.grid.check(psi)
        result: NDArray[np.complex128] = scipy.fft.ifftn(self.kinetic * scipy.fft.fftn(state))
        if self.rotation:
            x, y = self.grid.coordinates[:2]
            kx, ky = self.grid.wavenumbers[:2]
            speed = self.hbar * self.rotation
            result -= speed * x * scipy.fft.ifft(ky * scipy.fft.fft(state, axis=1), axis=1)
            result += speed * y * scipy.fft.ifft(kx * scipy.fft.fft(state, axis=0), axis=0)
        result += self.potential(t) * state
        if self.interaction:
            result += self.interaction * self._density(state) * state
        return result

    def energy(self, psi: ArrayLike, t: float = 0.0) -> float:
        """Energy per particle of ``psi``, which is normalised first."""
        state = self.grid.normalize(psi)
        density = np.abs(state) ** 2
        spectrum = np.abs(scipy.fft.fftn(state)) ** 2
        energy = float(np.sum(self.kinetic * spectrum)) * self.grid.cell_volume / self.grid.size
        if self.rotation:
            energy -= self.hbar * self.rotation * self.grid.angular_momentum(state)
        contact = self.interaction / (1 + self.power) * density**self.power
        return energy + self.grid.integrate(density * (self.potential(t) + contact))
