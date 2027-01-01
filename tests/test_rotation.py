"""States seen from axes that turn, and their vortices."""

import numpy as np
import pytest

from qfsplitstep import (
    ConvergenceError,
    Grid,
    Hamiltonian,
    evolve,
    find_vortices,
    gaussian_packet,
    ground_state,
)


def trap(x, y, z=0.0):
    return (x**2 + y**2 + z**2) / 2


def coherent_state(grid, t, turning):
    """Packet that goes around an isotropic trap, seen from axes that turn."""
    x, y = grid.coordinates[:2]
    cos, sin = np.cos(turning * t), np.sin(turning * t)
    psi = np.ones(grid.shape, dtype=complex)
    for q, q0, k0 in ((x * cos - y * sin, 2.0, 0.3), (x * sin + y * cos, 0.5, 1.0)):
        place = q0 * np.cos(t) + k0 * np.sin(t)
        speed = k0 * np.cos(t) - q0 * np.sin(t)
        psi = psi * np.exp(-((q - place) ** 2) / 2 + 1j * speed * (q - place / 2) - 0.5j * t)
    if grid.ndim == 3:
        psi = psi * np.exp(-(grid.coordinates[2] ** 2) / 2 - 0.5j * t)
    return grid.normalize(psi)


@pytest.mark.parametrize(("order", "dt"), [(2, 0.05), (4, 0.1)])
def test_order_of_the_method_with_rotation(order, dt):
    grid = Grid((64, 64), 18.0)
    system = Hamiltonian(grid, trap, rotation=0.7)
    errors = []
    for step in (dt, dt / 2):
        count = round(3 / step)
        final = evolve(system, coherent_state(grid, 0, 0.7), step, count, order=order).final
        errors.append(grid.norm(final - coherent_state(grid, 3, 0.7)))
    assert errors[0] < 1e-2
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.05)


def test_rotation_in_three_dimensions():
    grid = Grid((40, 40, 24), (16.0, 16.0, 11.0))
    system = Hamiltonian(grid, trap, rotation=-0.4)
    final = evolve(system, coherent_state(grid, 0, -0.4), 0.05, 20, order=4).final
    np.testing.assert_allclose(final, coherent_state(grid, 1, -0.4), atol=1e-5)


def test_one_long_step_without_potential_is_exact():
    grid = Grid((96, 96), 24.0)
    system = Hamiltonian(grid, rotation=0.9)
    start = gaussian_packet(grid, center=(1.0, -0.5), width=(1.0, 0.8), wavevector=(0.5, 1.0))
    once = evolve(system, start, 1.0, 1).final
    often = evolve(system, start, 0.01, 100).final
    np.testing.assert_allclose(once, often, atol=1e-10)
    # The axes turn, and the packet stays where it was going.
    still = evolve(Hamiltonian(grid), start, 1.0, 1).final
    x, y = grid.coordinates
    place = [grid.integrate(abs(still) ** 2 * q) for q in (x, y)]
    seen = [grid.integrate(abs(once) ** 2 * q) for q in (x, y)]
    cos, sin = np.cos(0.9), np.sin(0.9)
    assert seen == pytest.approx(
        [place[0] * cos + place[1] * sin, place[1] * cos - place[0] * sin], abs=1e-9
    )


def test_one_vortex_has_one_unit_of_angular_momentum():
    grid = Grid((64, 64), 14.0)
    x, y = grid.coordinates
    vortex = grid.normalize((x + 1j * y) * np.exp(-(x**2 + y**2) / 2))
    assert grid.angular_momentum(vortex) == pytest.approx(1)
    assert grid.angular_momentum(vortex.conj()) == pytest.approx(-1)
    system = Hamiltonian(grid, trap, rotation=0.3)
    assert system.energy(vortex) == pytest.approx(2 - 0.3)
    assert grid.norm(system.apply(vortex) - 1.7 * vortex) < 1e-8


def test_the_centre_of_the_gas_does_not_feel_the_interaction():
    # Kohn's theorem: in a harmonic trap the centre moves as one particle.
    grid = Grid((80, 80), 22.0)
    turning = 0.5
    system = Hamiltonian(grid, trap, interaction=60.0, rotation=turning)
    start = ground_state(Hamiltonian(grid, trap, interaction=60.0), tol=1e-9)
    x, y = grid.coordinates
    moved = np.roll(start.state, 6, axis=0)
    first = 6 * grid.spacing[0]
    result = evolve(system, moved, 0.005, 400, save_every=100)
    for t, density in zip(result.times, result.density, strict=True):
        centre = complex(grid.integrate(density * x), grid.integrate(density * y))
        assert centre == pytest.approx(first * np.cos(t) * np.exp(-1j * turning * t), abs=1e-4)


# Antoine, Levitt and Tang, J. Comput. Phys. 343, 92 (2017), tables 2 and 3.
@pytest.mark.parametrize(("turning", "energy"), [(0.5, 8.0197), (0.9, 4.7777)])
def test_published_energies(turning, energy):
    grid = Grid((128, 128), 26.0)
    system = Hamiltonian(grid, trap, interaction=500.0, rotation=turning)
    result = ground_state(system, tol=1e-5)
    assert result.energy == pytest.approx(energy, abs=1.5e-4)
    assert system.energy(result.state) == pytest.approx(result.energy, rel=1e-9)
    vortices = find_vortices(grid, result.state)
    assert set(vortices.signs) == {1}


def test_a_lattice_of_vortices_stays_still():
    grid = Grid((96, 96), 20.0)
    system = Hamiltonian(grid, trap, interaction=200.0, rotation=0.7)
    start = ground_state(system, tol=1e-8, attempts=2)
    dt = 0.5 * system.longest_step
    final = evolve(system, start.state, dt, round(2 / dt), order=4).final
    np.testing.assert_allclose(abs(final), abs(start.state), atol=1e-6)


def test_the_first_vortex_enters_where_its_energy_says():
    # The vortex is better above W = E(1) - E(0), both without rotation.
    grid = Grid((96, 96), 18.0)
    still = Hamiltonian(grid, trap, interaction=100.0)
    x, y = grid.coordinates
    none = ground_state(still).energy
    slow = Hamiltonian(grid, trap, interaction=100.0, rotation=1e-6)
    start = (x + 1j * y) * np.exp(-(x**2 + y**2) / 8)
    limit = ground_state(slow, guess=start, tol=1e-6).energy - none
    for factor, expected in ((0.97, 0), (1.03, 1)):
        system = Hamiltonian(grid, trap, interaction=100.0, rotation=factor * limit)
        state = ground_state(system, tol=1e-6).state
        assert len(find_vortices(grid, state)) == expected
        assert grid.angular_momentum(state) == pytest.approx(expected, abs=1e-3)


def test_negative_rotation_gives_the_mirror_image():
    grid = Grid((64, 64), 16.0)
    energies = []
    for turning in (0.6, -0.6):
        system = Hamiltonian(grid, trap, interaction=100.0, rotation=turning)
        result = ground_state(system, tol=1e-6)
        energies.append(result.energy)
        assert set(find_vortices(grid, result.state).signs) == {np.sign(turning)}
    assert energies[0] == pytest.approx(energies[1], rel=1e-6)


def test_places_of_the_vortices_are_exact():
    grid = Grid((96, 96), 24.0)
    x, y = grid.coordinates
    places = np.array([[0.513, 0.277], [-1.341, 0.123], [0.4, -1.9]])
    signs = [1, -1, 1]
    psi = np.exp(-(x**2 + y**2) / 4).astype(complex)
    for (x0, y0), sign in zip(places, signs, strict=True):
        psi *= (x - x0) + 1j * sign * (y - y0)
    found = find_vortices(grid, psi, edge=1e-3)
    assert len(found) == 3
    np.testing.assert_allclose(found.positions, places, atol=1e-8)
    assert found.signs.tolist() == signs
    assert len(find_vortices(grid, gaussian_packet(grid))) == 0


@pytest.mark.parametrize("power", [2 / 3, 2.0])
def test_other_powers_of_the_density(power):
    grid = Grid(256, 24.0)
    system = Hamiltonian(grid, lambda x: x**2 / 2, interaction=30.0, power=power)
    result = ground_state(system, tol=1e-9)
    rest = system.apply(result.state) - result.chemical_potential * result.state
    assert grid.norm(rest) < 1e-6
    assert system.energy(result.state) == pytest.approx(result.energy, rel=1e-10)
    final = evolve(system, result.state, 0.002, 500, order=4).final
    np.testing.assert_allclose(abs(final), abs(result.state), atol=1e-6)


def test_energy_of_bosons_that_cannot_cross():
    # With power 2 and g = (pi N)^2 / 2 the gas has the density of N free
    # fermions, and the energy of each one is N / 2 when N is large.
    number = 40
    system = Hamiltonian(
        Grid(512, 40.0), lambda x: x**2 / 2, interaction=(np.pi * number) ** 2 / 2, power=2.0
    )
    assert ground_state(system).energy == pytest.approx(number / 2, rel=2e-3)


def test_wrong_input():
    line, plane = Grid(32, 10.0), Grid((32, 32), 10.0)
    with pytest.raises(ValueError, match="2 or 3 axes"):
        Hamiltonian(line, rotation=0.1)
    with pytest.raises(ValueError, match="rotation must be finite"):
        Hamiltonian(plane, rotation=np.inf)
    with pytest.raises(ValueError, match="power must be"):
        Hamiltonian(plane, power=0)
    with pytest.raises(ValueError, match="2 or 3 axes"):
        line.angular_momentum(np.ones(32))
    with pytest.raises(ValueError, match="2 axes"):
        find_vortices(line, np.ones(32))
    with pytest.raises(ValueError, match="edge"):
        find_vortices(plane, np.ones((32, 32)), edge=1)
    turning = Hamiltonian(plane, trap, rotation=0.5)
    with pytest.raises(ValueError, match="one radian"):
        evolve(turning, gaussian_packet(plane), 3.0, 1)
    with pytest.raises(ValueError, match="attempts"):
        ground_state(turning, attempts=0)


def test_a_gas_that_flies_away():
    system = Hamiltonian(Grid((48, 48), 12.0), trap, interaction=50.0, rotation=1.2)
    with pytest.raises(ValueError, match="larger box or less rotation"):
        ground_state(system, attempts=1, tol=1e-2)


def test_noise_grows_above_the_longest_step():
    grid = Grid((32, 32), 10.0)
    system = Hamiltonian(grid, trap, interaction=100.0)
    limit = system.longest_step
    assert limit == pytest.approx(1 / (np.pi / grid.spacing[0]) ** 2 * np.pi)
    rng = np.random.default_rng(3)
    noise = 1 + 1e-6 * rng.normal(size=grid.shape)
    start = grid.normalize(ground_state(system, tol=1e-9).state * noise)
    with pytest.warns(UserWarning, match="noise can grow"):
        long = evolve(system, start, 1.9 * limit, round(40 / (1.9 * limit))).final
    short = evolve(system, start, 0.9 * limit, round(40 / (0.9 * limit))).final
    assert grid.norm(abs(short) - abs(start)) < 1e-4
    assert grid.norm(abs(long) - abs(start)) > 1e-2


def test_a_lattice_that_needs_more_iterations():
    system = Hamiltonian(Grid((48, 48), 14.0), trap, interaction=100.0, rotation=0.7)
    with pytest.raises(ConvergenceError, match="number of attempts"):
        ground_state(system, max_iterations=3)
