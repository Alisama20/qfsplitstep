"""The faster a condensate turns, the more vortices it has.

Finds the state of lowest energy of the same gas with four rotations, and the
vortices of each one. Writes ``rotating_gas.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from qfsplitstep import Grid, Hamiltonian, find_vortices, ground_state

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def main():
    grid = Grid((128, 128), 24.0)
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True, layout="constrained")
    for axis, turning in zip(axes, (0.35, 0.5, 0.8, 0.93), strict=True):
        system = Hamiltonian(
            grid, lambda x, y: (x**2 + y**2) / 2, interaction=500.0, rotation=turning
        )
        state = ground_state(system, tol=1e-5).state
        vortices = find_vortices(grid, state)
        momentum = grid.angular_momentum(state)
        print(f"{turning}: {len(vortices)} vortices, {momentum:.3f} units of angular momentum")
        axis.imshow(
            abs(state.T) ** 2,
            extent=(-12, 12, -12, 12),
            origin="lower",
            cmap="magma",
            interpolation="bilinear",
        )
        count = len(vortices)
        axis.set(title=f"{turning} of the trap: {count} vort{'ex' if count == 1 else 'ices'}")
        axis.set(xlabel="x", xlim=(-10.5, 10.5), ylim=(-10.5, 10.5))
    axes[0].set_ylabel("y")
    figure.savefig(IMAGES / "rotating_gas.png", dpi=150)


if __name__ == "__main__":
    main()
