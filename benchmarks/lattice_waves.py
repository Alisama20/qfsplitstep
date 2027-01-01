"""Waves of a lattice of vortices, against the ones that were measured.

Coddington et al. (2003) made condensates of rubidium that turn almost as fast as their trap allows,
with about a hundred vortices or more in a triangular lattice. They pulled the centre of the gas
with a laser for 125 ms and saw the lattice bend from side to side, about once in a second. The
theory of that moment gave frequencies 1.5 to 3.6 times larger.

Here the same laser pulls the same gas, and the vortices are followed one by one. Nothing is fitted.
The number of atoms is the one that gives the size of the gas in their figure 3b.

The gas is thick along the axis, so it is solved in two dimensions, with the power 2/3 of the
density.

Run it with the numbers of some of the points to do only these: ``lattice_waves.py 1 8``.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.constants import h, k
from scipy.optimize import minimize

import qfsplitstep as qf

TRAP = (8.3, 8.3, 5.2)  # Hz
# Turns over the frequency of the trap, distance between vortices over the radius of the gas and
# times the turns, and frequency (Hz) with its error. From the drawing of figures 3a and 3b.
MEASURED = np.array(
    [
        [0.842, 0.1468, 1.20, 0.06],
        [0.866, 0.1493, 1.17, 0.03],
        [0.924, 0.1303, 0.85, 0.03],
        [0.948, 0.1143, 0.60, 0.03],
        [0.949, 0.1134, 0.57, 0.03],
        [0.953, 0.1091, 0.57, 0.02],
        [0.956, 0.1130, 0.54, 0.03],
        [0.957, 0.1135, 0.60, 0.03],
        [0.973, 0.1065, 0.39, 0.03],
        # These two have fewer atoms.
        [0.956, 0.1433, 0.62, 0.04],
        [0.976, 0.1155, 0.38, 0.04],
    ]
)


def atoms(turning, spacing):
    """Return the atoms and the radius of a gas, from the distance between its vortices."""
    rubidium = qf.ATOMS["rubidium-87"]
    hbar, trap = h / (2 * np.pi), 2 * np.pi * np.array(TRAP)
    distance = np.sqrt(2 * np.pi * hbar / (np.sqrt(3) * rubidium.mass * turning * trap[0]))
    radius = distance / spacing
    felt = trap * np.sqrt([1 - turning**2, 1 - turning**2, 1])
    depth = rubidium.mass * felt[0] ** 2 * radius**2 / 2
    contact = 4 * np.pi * hbar**2 * rubidium.scattering_length / rubidium.mass
    density = 16 * np.sqrt(2) * np.pi * depth**2.5 / (15 * contact * rubidium.mass**1.5)
    return density / np.prod(felt), radius


def turned(before, after):
    """How far each vortex went around the centre, without the turn of them all."""
    near = np.argmin(np.linalg.norm(after[:, None] - before[None], axis=2), axis=0)
    old, new = (places[:, 0] + 1j * places[:, 1] for places in (before, after[near]))
    return np.abs(old) * np.angle(new * old.conj())


def fit(times, motion):
    """Frequencies (Hz) of the two waves in all the columns of ``motion``, and the part left out."""

    def missed(values):
        waves = [np.ones_like(times)]
        for frequency, loss in np.reshape(values, (2, 2)):
            fade, phase = np.exp(-loss * times), 2 * np.pi * frequency * times
            waves += [fade * np.cos(phase), fade * np.sin(phase)]
        waves = np.stack(waves, axis=1)
        left = motion - waves @ np.linalg.lstsq(waves, motion, rcond=None)[0]
        return np.sqrt(np.sum(left**2) / np.sum((motion - motion.mean(axis=0)) ** 2))

    some = np.arange(0.15, 4, 0.05)
    pairs = [(slow, 0.0, fast, 0.0) for slow in some for fast in some if fast > 1.25 * slow]
    start = min(pairs, key=missed)
    best = minimize(missed, start, method="Nelder-Mead", options={"maxiter": 4000})
    # The published frequencies are also the ones without the loss.
    return np.hypot(best.x[::2], best.x[1::2] / (2 * np.pi)), best.fun


def simulate(turning, spacing, measured):
    """Frequencies (Hz) of the two slowest waves of the lattice, and the motion of the vortices."""
    number, radius = atoms(turning, spacing / turning)
    gas = qf.trapped_gas("rubidium-87", number, TRAP, rotation=turning * TRAP[0], disc="thick")
    still = qf.ground_state(gas, tol=3e-6, attempts=3)
    x, y = gas.grid.coordinates
    # A laser that draws atoms to the centre: 0.4 nK deep and 40 um wide.
    laser = 0.4e-9 * k * np.exp(-4 * np.log(2) * (x**2 + y**2) / 40e-6**2)
    pulled = gas.with_potential(gas.potential() - laser)
    steps = int(np.ceil(0.125 / gas.longest_step))
    psi = qf.evolve(pulled, still.state, 0.125 / steps, steps).final

    # A picture each 10 ms, for 1.6 periods of the measured wave. The mean of six pictures does not
    # see the gas that breathes at 16.6 Hz.
    pictures = int(np.ceil(160 / measured))
    steps = int(np.ceil(0.01 / gas.longest_step))
    film = qf.evolve(gas, psi, 0.01 / steps, steps * pictures, save_every=steps)
    places = qf.find_vortices(gas.grid, still.state).positions
    places = places[np.linalg.norm(places, axis=1) < 0.75 * radius]
    moves = np.array(
        [turned(places, qf.find_vortices(gas.grid, psi).positions) for psi in film.states]
    )
    moves = np.array([np.convolve(move, np.ones(6) / 6, "valid") for move in moves.T]).T / radius
    times = film.times[: len(moves)] + 0.025

    # The vortices at the same distance from the centre move together in this wave.
    far = np.linalg.norm(places, axis=1) / radius
    rings = np.digitize(far, np.arange(0, 0.6, 0.125))
    chosen = [(rings == ring) & (far > 0.05) & (far < 0.6) for ring in np.unique(rings)]
    bend = np.array([moves[:, ring].mean(axis=1) for ring in chosen if ring.any()]).T
    waves, missed = fit(times, bend)
    vortices = len(qf.find_vortices(gas.grid, still.state))
    return number, vortices, waves, missed, moves, places / radius


def draw(results):
    """Write the figure of the README."""
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    *_, moves, places = results[2]
    ring = np.linalg.norm(places, axis=1)
    inner = moves[:, (ring > 0.2) & (ring < 0.5)].mean(axis=1)
    swing = moves[np.argmax(inner)] - moves[np.argmin(inner)]
    around = np.stack([-places[:, 1], places[:, 0]], axis=1) / np.maximum(ring, 1e-9)[:, None]
    arrows = 8 * (swing * (ring > 0.05))[:, None] * around
    left.plot(*places.T, "o", color="0.75", ms=5)
    left.quiver(*places.T, *arrows.T, angles="xy", scale_units="xy", scale=1, color="#eb6834")
    left.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.5"))
    left.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), aspect="equal")
    left.set(xlabel="x / radius of the gas", ylabel="y / radius of the gas")
    left.set(xticks=[-1, -0.5, 0, 0.5, 1], yticks=[-1, -0.5, 0, 0.5, 1])
    left.set_title("Half a wave, with the movement x 8")

    turning, spacing, value, error = MEASURED.T
    right.plot(turning, 1.43 * spacing * TRAP[0], "^", color="0.6", label="theory of 2002")
    right.errorbar(turning, value, error, fmt="o", color="#2a78d6", capsize=3, label="measured")
    ours = [result[2][0] for result in results]
    right.plot(turning, ours, "s", color="#eb6834", mfc="none", ms=9, mew=1.8, label="this package")
    right.set(xlabel="rotation / frequency of the trap", ylabel="frequency of the wave (Hz)")
    right.set(ylim=(0, 1.9))
    right.legend(loc="lower left")
    figure.savefig(Path(__file__).parents[1] / "docs" / "images" / "lattice_waves.png", dpi=150)


def main():
    chosen = [int(text) for text in sys.argv[1:]] or range(len(MEASURED))
    rows = MEASURED[list(chosen)]
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread for each process
    with ProcessPoolExecutor(min(len(rows), (os.cpu_count() or 2) // 2)) as pool:
        results = list(pool.map(simulate, *rows[:, :3].T))
    print(
        "turns/trap  atoms (million)  vortices  measured (Hz)  this package  second wave  left out"
    )
    for (turning, _, value, error), result in zip(rows, results, strict=True):
        number, vortices, (slow, fast), rest = result[:4]
        print(
            f"{turning:.3f}       {number / 1e6:.2f}             {vortices:3d}       "
            f"{value:.2f} ± {error:.2f}    {slow:.3f}         {fast:.2f}         {rest:.2f}"
        )
    print("They measured the second wave once, at 0.95 and 2.3 million atoms: 1.1 ± 0.1 Hz")
    ratio = np.array([result[2][0] for result in results]) / rows[:, 2]
    print(f"calculated / measured: {ratio.mean():.3f}, and each one within {ratio.std():.3f}")
    assert np.all(np.abs(ratio - 1) < 0.2)
    if len(rows) == len(MEASURED):
        draw(results)


if __name__ == "__main__":
    main()
