"""Lowest energies of a gas that turns, against the published ones.

Antoine, Levitt and Tang (2017) give the lowest energy that they found from ten initial states and
with two methods, in tables 2 and 3: a harmonic trap in two dimensions, an interaction of 500 and
six rotations. Many states are almost as good as the best one, so this also checks the initial
states.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from qfsplitstep import Grid, Hamiltonian, find_vortices, ground_state

PUBLISHED = {0.5: 8.0197, 0.6: 7.5845, 0.7: 6.9726, 0.8: 6.0997, 0.9: 4.7777, 0.95: 3.7414}


def solve(turning):
    grid = Grid((128, 128), 26.0)
    system = Hamiltonian(grid, lambda x, y: (x**2 + y**2) / 2, interaction=500.0, rotation=turning)
    begin = perf_counter()
    result = ground_state(system)
    return result.energy, len(find_vortices(grid, result.state)), perf_counter() - begin


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread for each process
    with ProcessPoolExecutor(min(len(PUBLISHED), os.cpu_count() or 1)) as pool:
        results = list(pool.map(solve, PUBLISHED))
    print("rotation  vortices  published  this package  seconds")
    for (turning, published), (energy, count, time) in zip(PUBLISHED.items(), results, strict=True):
        print(
            f"{turning:.2f}      {count:3d}       {published:.4f}     {energy:.5f}       {time:.0f}"
        )
        assert energy < published + 1.5e-4


if __name__ == "__main__":
    main()
