"""Gases of real atoms."""

import numpy as np
import pytest

from qfsplitstep import ATOMS, Atom, find_vortices, ground_state, trapped_gas

PLANCK = 6.62607015e-34


@pytest.mark.parametrize("name", list(ATOMS))
def test_large_gas_without_kinetic_energy(name):
    # Thomas-Fermi: mu = (h f / 2) (15 N a / l)^(2/5), and the energy is 5/7 of it.
    gas = trapped_gas(name, 5e5, (30, 30, 30))
    result = ground_state(gas, tol=1e-5)
    length = np.sqrt(gas.hbar / (gas.mass * 2 * np.pi * 30))
    expected = 15 * (15 * 5e5 * ATOMS[name].scattering_length / length) ** 0.4
    assert result.chemical_potential / PLANCK == pytest.approx(expected, rel=0.02)
    assert result.energy / result.chemical_potential == pytest.approx(5 / 7, abs=0.01)


def test_few_atoms_are_an_oscillator():
    gas = trapped_gas(Atom(1.4e-25, 1e-12), 1, (20, 30, 50))
    assert ground_state(gas).energy / PLANCK == pytest.approx(50, rel=1e-3)


@pytest.mark.parametrize(("disc", "along", "error"), [("thin", 3000, 0.02), ("thick", 15, 0.05)])
def test_discs_against_three_dimensions(disc, along, error):
    traps = (60, 60, along)
    number = 3e3 if disc == "thin" else 2e5
    flat = ground_state(trapped_gas("rubidium-87", number, traps, disc=disc), tol=1e-6)
    solid = ground_state(trapped_gas("rubidium-87", number, traps), tol=1e-6)
    lowest = along / 2 if disc == "thin" else 0
    expected = solid.chemical_potential / PLANCK - lowest
    assert flat.chemical_potential / PLANCK == pytest.approx(expected, rel=error)


def test_a_finer_grid_changes_nothing():
    results = []
    for fineness in (1, 1.5):
        gas = trapped_gas(
            "rubidium-87", 1e5, (8, 8, 5), rotation=5.5, disc="thick", fineness=fineness
        )
        state = ground_state(gas, tol=1e-6)
        places = find_vortices(gas.grid, state.state).positions
        results.append((state.energy, len(places), np.hypot(*places.T).mean()))
    assert results[0][0] == pytest.approx(results[1][0], rel=3e-5)
    assert results[0][1] == results[1][1] > 5
    assert results[0][2] == pytest.approx(results[1][2], rel=5e-3)


def test_wrong_input():
    with pytest.raises(ValueError, match="unknown atom"):
        trapped_gas("gold", 1e5, (10, 10, 10))
    with pytest.raises(ValueError, match="three positive values"):
        trapped_gas("sodium-23", 1e5, (10, 10))
    with pytest.raises(ValueError, match="repel"):
        trapped_gas(Atom(1e-26, -1e-9), 1e5, (10, 10, 10))
    with pytest.raises(ValueError, match="flies away"):
        trapped_gas("sodium-23", 1e5, (10, 12, 10), rotation=-10)
    with pytest.raises(ValueError, match="disc"):
        trapped_gas("sodium-23", 1e5, (10, 10, 10), disc="flat")
