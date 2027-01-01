# qfsplitstep

[![CI](https://github.com/Alisama20/qfsplitstep/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/qfsplitstep/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qfsplitstep)](https://pypi.org/project/qfsplitstep/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

The Schrödinger and Gross-Pitaevskii equations in 1D, 2D and 3D, with split-step Fourier methods:

- **Condensates that turn, and their vortices.** The state of lowest energy, its vortices one by one, and how they move. With real atoms in SI units, or in any others.
- **Evolution in time** of order 2 and 4, in potentials that can change with time.
- **Ground states** with or without interaction, and **bound states** of any potential without storing a matrix.
- **Absorbing layers** for packets that leave the box.

![The same gas with four rotations, with 2, 5, 19 and 48 vortices](docs/images/rotating_gas.png)

*Density of the same condensate with four rotations, from 0.35 to 0.93 of the frequency of its trap. A superfluid cannot turn like a solid, and it makes holes instead: each one has one quantum of circulation around it, and together they form a lattice.* [`rotating_gas.py`](examples/rotating_gas.py)

It only needs NumPy and SciPy. The theory of the method is in a [report](#report), in English and Spanish.

## Installation

```bash
pip install qfsplitstep
```

## A condensate of real atoms

A hundred thousand atoms of rubidium in a trap of 8 Hz, that turn 7 times in a second:

```python
from qfsplitstep import evolve, find_vortices, ground_state, trapped_gas

gas = trapped_gas("rubidium-87", 1e5, (8, 8, 5), rotation=7, disc="thick")
result = ground_state(gas)  # some 3 seconds

vortices = find_vortices(gas.grid, result.state)
len(vortices)  # 19
vortices.positions  # in metres
gas.grid.angular_momentum(result.state)  # 9.66 times hbar for each atom
```

`trapped_gas` chooses the box and the grid. Rubidium 87, sodium 23 and metastable helium 4 are ready to use, and `Atom(mass, scattering_length)` is any other. With `disc="thick"` or `disc="thin"` the gas is solved in two dimensions, and without it in three.

Then anything can happen to the gas. Here a laser pulls its centre for 0.1 s:

```python
import numpy as np

x, y = gas.grid.coordinates
laser = 1e-32 * np.exp(-(x**2 + y**2) / 5e-6**2)  # in joules
pulled = gas.with_potential(gas.potential() - laser)

steps = int(np.ceil(0.1 / pulled.longest_step))
film = evolve(pulled, result.state, 0.1 / steps, steps)
```

## Against experiments and published results

![Vortices of a lattice and how a wave moves them, and frequency of the wave against the rotation, measured and calculated](docs/images/lattice_waves.png)

*A lattice of vortices can bend, like a soft solid, and then it swings once in a second or two. Left: how far each vortex of a gas of 2.3 million atoms goes in half a wave. Right: frequency of this wave in eleven gases.* [`lattice_waves.py`](benchmarks/lattice_waves.py)

Coddington et al. made these gases of rubidium and measured these waves in 2003 [1]. The theory of that moment gave frequencies 1.5 to 3.6 times larger. Here the same laser pulls the same gas, and the vortices are followed one by one. The number of atoms comes from the distance between vortices that they give, and nothing is fitted:

| | This package |
|---|---|
| Frequency of the wave in eleven gases, from 0.38 to 1.20 Hz | 7 % from the measured one on average, and 13 % in the worst case |
| A second wave, measured once at 1.1 ± 0.1 Hz | 1.1 to 1.2 Hz in the five gases that turn like that one |

Two more comparisons:

| | Result |
|---|---|
| Lowest energies of a gas with six rotations, by Antoine, Levitt and Tang [2] | the same five digits in the six, in 3 seconds or less each |
| Distance between vortices, measured at 11 places of three gases by Coddington et al. [3] | within 1.5 %, with one free radius for each gas that is 3 to 6 % from the calculated one |

The scripts are in [`benchmarks/`](benchmarks).

1. I. Coddington, P. Engels, V. Schweikhard and E. A. Cornell, *Observation of Tkachenko oscillations in rapidly rotating Bose-Einstein condensates*, [Phys. Rev. Lett. 91, 100402 (2003)](https://doi.org/10.1103/PhysRevLett.91.100402).
2. X. Antoine, A. Levitt and Q. Tang, *Efficient spectral computation of the stationary states of rotating Bose-Einstein condensates by preconditioned nonlinear conjugate gradient methods*, [J. Comput. Phys. 343, 92 (2017)](https://doi.org/10.1016/j.jcp.2017.04.040).
3. I. Coddington et al., *Experimental studies of equilibrium vortex properties in a Bose-condensed gas*, [Phys. Rev. A 70, 063607 (2004)](https://doi.org/10.1103/PhysRevA.70.063607).

## Packets, barriers and wells

<img align="right" width="300" alt="A wave packet crosses a double slit and interferes with itself" src="docs/images/double_slit.gif">

A Gaussian packet hits a barrier as high as its mean energy:

```python
import numpy as np
from qfsplitstep import Grid, Hamiltonian, evolve, gaussian_packet

grid = Grid(points=2048, length=400.0)
system = Hamiltonian(grid, lambda x: 0.5 / np.cosh(x) ** 2)
psi = gaussian_packet(grid, center=-50, width=8, wavevector=1.0)

result = evolve(system, psi, dt=0.05, steps=2200)

(x,) = grid.coordinates
transmitted = grid.integrate(abs(result.final) ** 2 * (x > 0))  # 0.690
```

The levels of a double well:

```python
from qfsplitstep import eigenstates

well = Hamiltonian(Grid(512, 12.0), lambda x: (x**2 - 4) ** 2 / 4)
energies, states = eigenstates(well, 6)
```

A condensate that turns, without units:

```python
def trap(x, y):
    return (x**2 + y**2) / 2


gas = Hamiltonian(Grid((128, 128), 24.0), trap, interaction=500.0, rotation=0.8)
ground_state(gas).energy  # 6.0997
```

Units are natural by default (`hbar = mass = 1`). Pass `mass` and `hbar` to use any others.

<br clear="right">

## Examples

Each script in [`examples/`](examples) writes the figure shown here. They also need Matplotlib and Pillow.

**Tunnelling** ([`tunnelling.py`](examples/tunnelling.py)). The transmission of the packet agrees with the exact result for this barrier to 4e-5.

![Packet before, during and after the barrier, and transmission against barrier height](docs/images/tunnelling.png)

**Two condensates that interfere** ([`condensate.py`](examples/condensate.py)). The ground state of a double well expands after the trap is switched off.

![Density of the condensate at three times](docs/images/condensate.png)

**Double slit** ([`double_slit.py`](examples/double_slit.py)). The colour is the modulus of the state, on its own scale in each frame.

![Modulus of the state at three times](docs/images/double_slit.png)

| Double well ([`bound_states.py`](examples/bound_states.py)) | Error against time step ([`convergence.py`](examples/convergence.py)) |
|:--:|:--:|
| ![Six lowest states of a double well](docs/images/bound_states.png) | ![Error of a coherent state after one period](docs/images/convergence.png) |

**A driven double well** ([`driven_double_well.py`](examples/driven_double_well.py)). A weak periodic tilt transfers population from the ground state to the first excited state and back. The dashed curve is the two-level Rabi prediction.

![First excited state population rising from zero to nearly one and returning to zero](docs/images/driven_double_well.png)

## Validation

| Check | Exact result | Agreement |
|---|---|---|
| Free Gaussian packet | closed form | 1e-10 |
| Coherent state, orders 2 and 4 | closed form | measured order within 0.05 |
| Oscillator pushed by a periodic force | classical trajectory | measured order within 0.1 |
| Packet through an Eckart barrier | analytic transmission | 1e-5 |
| Moving bright soliton | closed form | 1e-7 |
| Oscillator levels in 1D, 2D and 3D | $n + d/2$ | 1e-9 |
| Morse levels, with other `mass` and `hbar` | closed form | 1e-8 |
| Bright soliton as ground state | $\mu = -g^2/8$ | 1e-9 |
| Trapped condensate, strong interaction | Thomas-Fermi limit | 0.1 % |
| Coherent state seen from axes that turn, orders 2 and 4 | closed form | measured order within 0.05 |
| Centre of a gas that turns and interacts | the same as one particle (Kohn) | 1e-4 |
| Places of three vortices | closed form | 1e-8 |
| Bosons that cannot cross, in one dimension | energy of free fermions | 0.2 % |

These are the tolerances of the test suite, which runs on Linux, macOS and Windows.

## Report

A 17-page report explains the mathematics the library is built on, in two languages:

| | PDF | LaTeX source |
|---|---|---|
| English | [Discrete and Fast Fourier Transform](report-en.pdf) | [`latex/main_EN.tex`](latex/main_EN.tex) |
| Español | [Transformada de Fourier Discreta y Rápida](report-es.pdf) | [`latex/main_ES.tex`](latex/main_ES.tex) |

It derives the FFT, builds it in a recursive and an iterative form, and checks both against transforms known in closed form. Then it applies the FFT to the Schrödinger equation, stationary and in time, and finds the ground state of the harmonic oscillator. Its figures come from the first version of the code. The two functions are still here, in [`qfsplitstep.radix2`](src/qfsplitstep/radix2.py), written to be read.

## How it works

The kinetic term is diagonal in Fourier space and the potential in real space, so each step alternates between the two:

```math
e^{-iH\,dt/\hbar} = e^{-iV\,dt/2\hbar}\; e^{-iT\,dt/\hbar}\; e^{-iV\,dt/2\hbar} + O(dt^3)
```

Every factor has modulus one, so the norm is conserved for any `dt`. With a rotation the middle factor is three shears of the grid, and it is still exact. Order 4 chains three of these steps (Yoshida, 1990). Ground states minimise the energy with a preconditioned conjugate gradient, from several lattices of vortices if the gas turns. Bound states use LOBPCG from SciPy.

[`docs/method.md`](docs/method.md) has the details, and how to choose the grid and the time step.

## Limitations

- The box is periodic. Use an absorbing layer, or a box large enough for the packet not to reach the edge.
- One particle, or one condensate at zero temperature in the mean-field approximation. There is no spin.
- With a rotation many states have almost the same energy, and the best one that it finds can still not be the lowest.
- Grids are uniform and Cartesian. Potentials with steep walls need a fine grid.

## Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project and run the checks.

## Citation

See [CITATION.cff](CITATION.cff), or use "Cite this repository" on GitHub.

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Mathematical and Numerical Complements* — Master's Degree in Physics: Radiation, Nanotechnology, Particles and Astrophysics, University of Granada, Spain.

## License

[MIT](LICENSE)
