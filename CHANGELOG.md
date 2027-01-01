# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0 a minor version can change the interface.

## [0.3.0] - 2027-01-01

### Added

- Gases that turn: `Hamiltonian(..., rotation=...)` in 2D and 3D, in `evolve` and in `ground_state` (#11).
- `find_vortices`: places and signs of the vortices of a state.
- `trapped_gas`, `Atom` and `ATOMS`: condensates of real atoms in SI units, with the grid that they need.
- `power` in `Hamiltonian`: other powers of the density, for thick discs of gas and for bosons that cannot cross.
- `Grid.angular_momentum`, `Hamiltonian.with_potential` and `Hamiltonian.longest_step`.
- Three comparisons with published energies and measurements, in `benchmarks/`.
- A time-dependent double-well example comparing the first excited state population with the Rabi prediction, by @ARTA-MA (#14).

### Changed

- `evolve` is about 1.5 times faster with interaction, because it joins the last part of each step with the first of the next one.
- `evolve` warns if the time step is so long that noise can grow with the interaction.

## [0.2.0] - 2026-12-22

### Changed

- The package is now `qfsplitstep`. It was `splitstep` in 0.1.0. Only the name in the imports changes.

### Added

- The report on the FFT and its use in quantum mechanics, in English and Spanish, with its LaTeX source.

## [0.1.0] - 2026-12-22

First release as an installable package.

### Added

- `Grid`, `Hamiltonian` and `gaussian_packet`, in 1D, 2D and 3D and in any units.
- `evolve`: split-step evolution of order 2 and 4, with static or time-dependent potentials, contact interaction and absorbing layers.
- `ground_state`: lowest state with or without interaction.
- `eigenstates`: lowest states of a linear Hamiltonian.
- Examples of tunnelling, a double slit, bound states, interference of condensates and convergence.

### Changed

- The FFT functions are now `splitstep.radix2.fft_recursive` and `splitstep.radix2.fft_iterative`.

### Fixed

- The FFT functions refuse empty and multidimensional input. Before, an empty signal caused endless recursion, and a matrix gave a wrong result without an error.
- The rounding error of the FFT functions no longer grows with the length of the signal.

### Removed

- The harmonic oscillator script, the plots of discrete transforms and the coursework report. They are in the tag `coursework`.

[Unreleased]: https://github.com/Alisama20/qfsplitstep/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Alisama20/qfsplitstep/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/qfsplitstep/releases/tag/v0.1.0
