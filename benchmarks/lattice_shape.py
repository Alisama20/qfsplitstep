"""Distance between the vortices of a lattice, against the one that was measured.

Coddington et al. (2004) measured the distance from each vortex to its six neighbours in three
condensates of rubidium. It is a little larger far from the centre, where the gas is thinner. The
values are from the drawing of their figure 2, in units of the radius of the gas. They say that this
radius has an error of up to 5 %, and the distances are divided by it. So there is one free number
for each gas, the radius, and the script also prints how much it has to change.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import qfsplitstep as qf

TRAP = (8.3, 8.3, 5.3)  # Hz
# Atoms, turns over the frequency of the trap, and distance from the centre and to the neighbours.
MEASURED = {
    (1.7e6, 0.55): [(0.028, 0.3055), (0.305, 0.3143)],
    (1.8e6, 0.67): [(0.046, 0.2439), (0.245, 0.2454), (0.459, 0.2500)],
    (2.8e6, 0.89): [
        (0.041, 0.1573),
        (0.160, 0.1571),
        (0.294, 0.1573),
        (0.412, 0.1579),
        (0.505, 0.1580),
        (0.597, 0.1593),
    ],
}


def lattice(case):
    """Distance of each vortex from the centre and to its six neighbours."""
    number, turning = case
    gas = qf.trapped_gas("rubidium-87", number, TRAP, rotation=turning * TRAP[0], disc="thick")
    result = qf.ground_state(gas, tol=1e-5, attempts=3)
    places = qf.find_vortices(gas.grid, result.state).positions
    felt = 2 * np.pi * TRAP[0] * np.sqrt(1 - turning**2)
    radius = np.sqrt(2 * result.chemical_potential / gas.mass) / felt
    apart = np.linalg.norm(places[:, None] - places[None], axis=2)
    neighbours = np.sort(apart, axis=1)[:, 1:7]
    # Those of the last ring do not have six neighbours around them.
    inside = neighbours[:, 5] < 1.3 * neighbours[0].mean()
    far = np.linalg.norm(places, axis=1)
    return far[inside] / radius, neighbours[inside].mean(axis=1) / radius, len(places), radius


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread for each process
    with ProcessPoolExecutor(len(MEASURED)) as pool:
        results = list(pool.map(lattice, MEASURED))
    for (number, turning), (far, apart, count, radius) in zip(MEASURED, results, strict=True):
        places, values = np.array(MEASURED[number, turning]).T
        ours = np.array([apart[np.argsort(np.abs(far - place))[:6]].mean() for place in places])
        size = np.mean(ours / values)
        print(f"{number / 1e6} million atoms that turn at {turning} of the trap: {count} vortices")
        print(f"  radius {1e6 * radius:.1f} um, and {1e6 * radius * size:.1f} um fits better")
        print("  from the centre  measured  this package, with that radius")
        for row in zip(places, values, ours / size, strict=True):
            print("  {:.2f}             {:.4f}    {:.4f}".format(*row))
        assert abs(size - 1) < 0.07
        assert np.all(np.abs(ours / size / values - 1) < 0.02)


if __name__ == "__main__":
    main()
