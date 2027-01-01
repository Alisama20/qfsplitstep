"""Condensates of real atoms, in SI units."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from qfsplitstep.grid import Grid
from qfsplitstep.hamiltonian import Hamiltonian

__all__ = ["ATOMS", "Atom", "trapped_gas"]

HBAR = 1.054571817e-34
DALTON = 1.66053906892e-27
BOHR = 5.29177210544e-11


@dataclass(frozen=True)
class Atom:
    """An atom at low temperature.

    Attributes
    ----------
    mass
        Mass, in kg.
    scattering_length
        How much two atoms repel each other, in metres. It is negative if they
        attract each other.
    """

    mass: float
    scattering_length: float


ATOMS = {
    "helium-4": Atom(4.002603 * DALTON, 142.0 * BOHR),
    "sodium-23": Atom(22.989769 * DALTON, 54.54 * BOHR),
    "rubidium-87": Atom(86.909181 * DALTON, 100.4 * BOHR),
}
"""Atoms in the states most used in the laboratory, without a magnetic resonance."""


def trapped_gas(
    atom: str | Atom,
    number: float,
    frequencies: Sequence[float],
    *,
    rotation: float = 0.0,
    disc: Literal["thick", "thin"] | None = None,
    fineness: float = 1.0,
) -> Hamiltonian:
    """Hamiltonian of a condensate in a harmonic trap, with a grid of the right size.

    Lengths are in metres, times in seconds and energies in joules.

    Parameters
    ----------
    atom
        A name of :data:`ATOMS`, or any other :class:`Atom`.
    number
        Number of atoms. They must repel each other.
    frequencies
        Frequencies of the trap along x, y and z, in Hz.
    rotation
        Turns per second about z. It must be slower than the trap.
    disc
        Solve it in two dimensions, for a gas in which all the layers do the
        same. With ``"thick"`` the interaction decides the shape along z, and
        with ``"thin"`` the trap does.
    fineness
        Number of points in each direction, compared with the usual one.

    Examples
    --------
    >>> from qfsplitstep import ground_state, trapped_gas
    >>> gas = trapped_gas("sodium-23", 2e5, (40, 40, 40))
    >>> result = ground_state(gas)
    >>> round(result.chemical_potential / 6.62607015e-34)  # in Hz
    471
    """
    kind = ATOMS[atom] if isinstance(atom, str) and atom in ATOMS else atom
    if isinstance(kind, str):
        raise ValueError(f"unknown atom {kind!r}; use one of {', '.join(ATOMS)}, or an Atom")
    traps = [float(value) for value in frequencies]
    if len(traps) != 3 or not all(np.isfinite(value) and value > 0 for value in traps):
        raise ValueError(f"frequencies needs three positive values, got {frequencies}")
    if not (number > 0 and kind.scattering_length > 0):
        raise ValueError("the gas needs some atoms, and they must repel each other")
    if abs(rotation) >= min(traps[:2]):
        raise ValueError("the gas flies away if it turns as fast as the trap, or faster")
    if disc not in (None, "thick", "thin"):
        raise ValueError(f"disc must be 'thick', 'thin' or None, got {disc!r}")
    mass = kind.mass
    omega = 2 * np.pi * np.array(traps)
    turning = 2 * np.pi * rotation
    # The trap as the gas feels it, with the centrifugal force.
    felt = np.sqrt(omega**2 - np.array([turning**2, turning**2, 0.0]))
    strength = 4 * np.pi * HBAR**2 * kind.scattering_length * number / mass
    power = 1.0
    if disc == "thin":
        strength *= np.sqrt(mass * omega[2] / (2 * np.pi * HBAR))
        filled = np.sqrt(strength * mass * felt[0] * felt[1] / np.pi)
    else:
        filled = (15 * strength * mass**1.5 * np.prod(felt) / (16 * np.sqrt(2) * np.pi)) ** 0.4
    if disc == "thick":
        strength = (0.75 * strength * omega[2] * np.sqrt(mass / 2)) ** (2 / 3)
        power = 2 / 3
    axes = 3 if disc is None else 2
    lengths, points = [], []
    for k in range(axes):
        size = np.sqrt(HBAR / (mass * felt[k]))
        radius = np.hypot(np.sqrt(2 * filled / mass) / felt[k], 1.5 * size)
        # Outside that radius the gas ends in a layer of this thickness.
        layer = (size**4 / (2 * radius)) ** (1 / 3)
        length = 2 * radius + 8 * layer
        # The largest wavenumber: of the vortices in the centre, and of the turning edge.
        largest = 2.5 * np.sqrt(2 * mass * filled + HBAR * mass * felt[k]) / HBAR
        if k < 2:
            largest = np.hypot(largest, mass * turning * radius / HBAR)
        count = fineness * length * largest / np.pi
        lengths.append(float(length))
        points.append(4 * _good_size(int(np.ceil(count / 4))))
    return Hamiltonian(
        Grid(points, lengths),
        lambda *r: sum(mass * w**2 * q**2 / 2 for w, q in zip(omega[: len(r)], r, strict=True)),
        mass=mass,
        hbar=HBAR,
        interaction=float(strength),
        power=power,
        rotation=float(turning),
    )


def _good_size(least: int) -> int:
    """Return the next integer without prime factors above 5."""
    while True:
        rest = least
        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor
        if rest == 1:
            return max(least, 4)
        least += 1
