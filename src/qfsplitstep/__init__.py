"""Split-step Fourier solver for the Schrödinger and Gross-Pitaevskii equations."""

from qfsplitstep.evolution import Evolution, absorbing_layer, evolve
from qfsplitstep.gases import ATOMS, Atom, trapped_gas
from qfsplitstep.grid import Grid
from qfsplitstep.hamiltonian import Hamiltonian
from qfsplitstep.states import gaussian_packet
from qfsplitstep.stationary import ConvergenceError, GroundState, eigenstates, ground_state
from qfsplitstep.vortices import Vortices, find_vortices

__version__ = "0.3.0"

__all__ = [
    "ATOMS",
    "Atom",
    "ConvergenceError",
    "Evolution",
    "Grid",
    "GroundState",
    "Hamiltonian",
    "Vortices",
    "absorbing_layer",
    "eigenstates",
    "evolve",
    "find_vortices",
    "gaussian_packet",
    "ground_state",
    "trapped_gas",
]
