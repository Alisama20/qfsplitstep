"""Ground states and bound states."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.fft
import scipy.sparse.linalg
from numpy.typing import ArrayLike, NDArray

from qfsplitstep.grid import Grid
from qfsplitstep.hamiltonian import Hamiltonian

__all__ = ["ConvergenceError", "GroundState", "eigenstates", "ground_state"]

Real = NDArray[np.float64]


class ConvergenceError(RuntimeError):
    """A stationary state did not reach the requested tolerance."""


@dataclass(frozen=True)
class GroundState:
    """Result of :func:`ground_state`.

    Attributes
    ----------
    energy
        Energy per particle.
    chemical_potential
        Eigenvalue of the equation. Equal to ``energy`` without interaction.
    state
        Normalised state. It is real without rotation, and complex with it.
    residual
        Norm of ``H psi - chemical_potential * psi``.
    iterations
        Iterations needed.
    """

    energy: float
    chemical_potential: float
    state: NDArray[Any]
    residual: float
    iterations: int


class _Problem:
    """Dimensionless form of the static problem, with a unit vector as state.

    A state ``u`` here has ``sum(abs(u)**2) == 1``, and it is real without
    rotation. Energies are divided by the smallest kinetic energy of the box and
    measured from the potential minimum.
    """

    def __init__(self, hamiltonian: Hamiltonian, every: int = 1) -> None:
        if hamiltonian.time_dependent:
            raise ValueError("a time-dependent Hamiltonian has no stationary states")
        full = hamiltonian.grid
        grid = Grid([n // every for n in full.shape], full.lengths) if every > 1 else full
        self.grid = grid
        self.shape = grid.shape
        self.axes = tuple(range(-grid.ndim, 0))
        self.unit = hamiltonian.hbar**2 * (2 * np.pi / max(grid.lengths)) ** 2
        self.unit /= 2 * hamiltonian.mass
        potential = hamiltonian.potential()[(slice(None, None, every),) * grid.ndim]
        self.offset = float(potential.min())
        self.potential: Real = (potential - self.offset) / self.unit
        scale = hamiltonian.hbar**2 / (2 * hamiltonian.mass * self.unit)
        self.kinetic: Real = scale * grid.k_squared
        self.power = hamiltonian.power
        self.coupling = hamiltonian.interaction / (grid.cell_volume**self.power * self.unit)
        self.turning = bool(hamiltonian.rotation)
        if self.turning:
            x, y = grid.coordinates[:2]
            speed = hamiltonian.hbar * hamiltonian.rotation / self.unit
            self.along_x: Real = scale * grid.wavenumbers[0] ** 2 + speed * y * grid.wavenumbers[0]
            self.along_y: Real = -speed * x * grid.wavenumbers[1]
            for k in grid.wavenumbers[1:]:
                self.along_y = self.along_y + scale * k**2
            # Kinetic energy seen by the gas that turns, along x and along the rest.
            drag = hamiltonian.mass * hamiltonian.rotation / hamiltonian.hbar
            self.still_x: Real = scale * (grid.wavenumbers[0] + drag * y) ** 2
            self.still_y: Real = scale * (grid.wavenumbers[1] - drag * x) ** 2
            if grid.ndim == 3:
                self.still_y = self.still_y + scale * grid.wavenumbers[2] ** 2
            # What holds the gas: the potential without the centrifugal force.
            force = hamiltonian.mass * hamiltonian.rotation**2 / (2 * self.unit)
            self.holding: Real = self.potential - force * (x**2 + y**2)
        else:
            # Half of the last axis is enough for the transform of a real array.
            self.kinetic = self.kinetic[..., : grid.shape[-1] // 2 + 1]
            self.holding = self.potential

    def filter(self, factor: Real, u: NDArray[Any]) -> NDArray[Any]:
        """Multiply a real ``u`` by ``factor`` in Fourier space."""
        spectrum = factor * scipy.fft.rfftn(u, axes=self.axes)
        result: NDArray[Any] = scipy.fft.irfftn(spectrum, s=self.shape, axes=self.axes)
        return result

    def smooth(self, scale: float, u: NDArray[Any]) -> NDArray[Any]:
        """Divide ``u`` by ``1 + kinetic / scale``, which is most of what the inverse of H does.

        Far from the centre a gas that turns has a large velocity and it costs
        no energy, so there the kinetic energy is the one seen from the turning
        axes. Its two parts do not commute, and this is only close to the inverse.
        """
        if not self.turning:
            return self.filter(1 / (1 + self.kinetic / scale), u)
        rest = tuple(range(1, u.ndim))
        half = 1 / np.sqrt(1 + self.still_x / scale)
        u = scipy.fft.ifft(half * scipy.fft.fft(u, axis=0), axis=0)
        u = scipy.fft.fftn(u, axes=rest, overwrite_x=True) / (1 + self.still_y / scale)
        u = scipy.fft.ifftn(u, axes=rest, overwrite_x=True)
        result: NDArray[Any] = scipy.fft.ifft(half * scipy.fft.fft(u, axis=0), axis=0)
        return result

    def linear(self, u: NDArray[Any]) -> NDArray[Any]:
        """Kinetic and potential terms, and the rotation."""
        result: NDArray[Any]
        if not self.turning:
            result = self.filter(self.kinetic, u)
        else:
            rest = tuple(range(1, u.ndim))
            result = scipy.fft.ifft(self.along_x * scipy.fft.fft(u, axis=0), axis=0)
            result += scipy.fft.ifftn(self.along_y * scipy.fft.fftn(u, axes=rest), axes=rest)
        result += self.potential * u
        return result


def _check(tol: float, max_iterations: int) -> None:
    if not 0 < tol < 1:
        raise ValueError(f"tol must be between 0 and 1, got {tol}")
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be 1 or more, got {max_iterations}")


def _dot(a: NDArray[Any], b: NDArray[Any]) -> float:
    """Real part of the product of two states, as if each one were a real vector."""
    return float(np.vdot(a, b).real)


def ground_state(
    hamiltonian: Hamiltonian,
    *,
    guess: ArrayLike | None = None,
    tol: float | None = None,
    max_iterations: int = 20_000,
    attempts: int = 6,
) -> GroundState:
    """State of lowest energy, with or without interaction.

    The energy is minimised on the sphere of normalised states with a
    preconditioned conjugate gradient. Unlike evolution in imaginary time, the
    result has no error from a time step.

    With a rotation there are many states that cannot lower their energy with
    small changes, with other numbers of vortices or in other places. So it
    starts from several states and keeps the best one. The true ground state can
    still be another one, with an energy that is a little lower.

    Parameters
    ----------
    hamiltonian
        System, with a static potential.
    guess
        Initial state. By default, a smooth one that follows the potential, or
        several ones with vortices if there is rotation.
    tol
        Residual at which to stop, relative to the energy scale of the state
        (the sum of its kinetic, potential and interaction terms). By default
        1e-8, or 1e-6 with rotation: a lattice of vortices is so soft that the
        last digits take long.
    max_iterations
        Iterations before giving up.
    attempts
        Number of states to start from if there is rotation and no ``guess``.
        They are compared on a coarser grid when this one allows it.

    Raises
    ------
    ConvergenceError
        If the residual is above ``tol`` after ``max_iterations``.
    """
    if tol is None:
        tol = 1e-6 if hamiltonian.rotation else 1e-8
    _check(tol, max_iterations)
    if attempts < 1:
        raise ValueError(f"attempts must be 1 or more, got {attempts}")
    problem, grid = _Problem(hamiltonian), hamiltonian.grid
    if guess is not None:
        start = grid.normalize(guess)
        if not problem.turning and np.linalg.norm(start.imag) > 1e-8 * np.linalg.norm(start):
            raise ValueError("the guess must be real")
        u: NDArray[Any] = start if problem.turning else start.real
    elif problem.turning:
        u = _best_start(hamiltonian, problem, attempts, max_iterations)
    else:
        # The noise breaks symmetries that would leave the search on a saddle point.
        noise = np.random.default_rng(0).random(grid.shape)
        middle = float(np.median(problem.potential))
        u = (1 + 0.1 * noise) / (1 + problem.potential / (1 + middle))
        u = problem.filter(1 / (1 + problem.kinetic) ** 0.5, u)
    u, energy, mu, residual, scale, iterations = _minimise(problem, u, tol, max_iterations)
    if not residual <= tol * scale:
        raise ConvergenceError(
            f"relative residual {residual / scale:.1e} after {max_iterations} iterations, "
            f"above tol = {tol:.1e}"
            + ("; try a larger tol or another number of attempts" if problem.turning else "")
        )
    if problem.turning:
        density = np.abs(u) ** 2
        edge = max(float(np.take(density, 0, axis=axis).max()) for axis in range(2))
        if edge > 1e-4 * float(density.max()):
            raise ValueError("the gas reaches the edge: it needs a larger box or less rotation")
    state = u / np.sqrt(grid.cell_volume)
    if not problem.turning:
        state = state * np.sign(state.sum() or 1)
    return GroundState(
        energy=energy * problem.unit + problem.offset,
        chemical_potential=mu * problem.unit + problem.offset,
        state=state,
        residual=residual * problem.unit,
        iterations=iterations,
    )


def _minimise(
    problem: _Problem, u: NDArray[Any], tol: float, max_iterations: int
) -> tuple[NDArray[Any], float, float, float, float, int]:
    """Lower the energy from ``u`` until the residual is ``tol``, or the iterations end."""
    g, p, holding = problem.coupling, problem.power, np.maximum(problem.holding, 0)
    u = u / np.linalg.norm(u)
    lu = problem.linear(u)
    step = old_gradient = np.zeros_like(u)
    old_product = 0.0
    for iteration in range(max_iterations + 1):
        density = np.abs(u) ** 2
        pressure = g * (density if p == 1 else density**p)
        gradient = lu + pressure * u
        mu = _dot(u, gradient)
        gradient -= mu * u
        residual = float(np.linalg.norm(gradient))
        contact = float(np.vdot(density, pressure))
        linear = _dot(u, lu)
        # A rotation makes the linear part smaller, so the scale does not count it.
        size = linear if not problem.turning else max(_dot(density, problem.holding), 0.0)
        scale = 1 + size + abs(contact)
        if residual <= tol * scale or iteration == max_iterations:
            break

        weight = 1 / np.sqrt(scale + holding + abs(pressure))
        z = weight * problem.smooth(scale, weight * gradient)
        product = _dot(gradient, z)
        beta = 0.0
        if old_product:
            beta = max((product - _dot(old_gradient, z)) / old_product, 0.0)
        direction = beta * step - z
        direction -= _dot(u, direction) * u
        if _dot(direction, gradient) >= 0:
            direction = -z + _dot(u, z) * u
        length = float(np.linalg.norm(direction))
        direction /= length
        old_gradient, old_product = gradient, product

        ld = problem.linear(direction)
        parts = linear, _dot(direction, lu), _dot(direction, ld)
        if p == 1:
            angle = _best_angle(*parts, _quartic(0.5 * g, density, u, direction))
        else:
            angle = _best_turn(*parts, g, p, u, direction)
        cos, sin = np.cos(angle), np.sin(angle)
        # The next iteration needs this direction with its length, moved along with u.
        step = length * (cos * direction - sin * u)
        u, lu = cos * u + sin * direction, cos * lu + sin * ld
        norm = np.linalg.norm(u)
        u, lu = u / norm, lu / norm
        if iteration % 50 == 49:
            lu = problem.linear(u)  # removes the rounding error of the updates
    return u, linear + contact / (1 + p), mu, residual, scale, iteration


def _best_start(
    hamiltonian: Hamiltonian, problem: _Problem, attempts: int, max_iterations: int
) -> NDArray[Any]:
    """State with vortices from which to start: the best of several, on a coarse grid."""
    small = problem
    mu = _filling(problem)
    edge = np.sqrt(2 * hamiltonian.mass * mu * problem.unit) / hamiltonian.hbar
    x, y = problem.grid.coordinates[:2]
    radius = np.sqrt(float(((x**2 + y**2) * (problem.holding < mu + problem.holding.min())).max()))
    edge += hamiltonian.mass * abs(hamiltonian.rotation) * radius / hamiltonian.hbar
    if all(n % 4 == 0 and np.pi * n / (2 * size) > 1.2 * edge for n, size in _sides(problem)):
        small = _Problem(hamiltonian, every=2)
    best, lowest = _with_vortices(hamiltonian, small, mu, 0), np.inf
    for attempt in range(attempts if attempts > 1 else 0):
        start = _with_vortices(hamiltonian, small, mu, attempt)
        found, energy, *_ = _minimise(small, start, 1e-5, min(max_iterations, 2000))
        if energy < lowest - 1e-9 * abs(energy):
            best, lowest = found, energy
    if small is problem:
        return best
    # The vortices can take long to find their places, and here each iteration is cheap.
    best = _minimise(small, best, 1e-5, max_iterations)[0]
    spectrum = scipy.fft.fftshift(scipy.fft.fftn(best))
    margins = [(n // 4, n // 4) for n in problem.shape]
    fine: NDArray[Any] = scipy.fft.ifftn(scipy.fft.ifftshift(np.pad(spectrum, margins)))
    return fine


def _sides(problem: _Problem) -> Iterator[tuple[int, float]]:
    return zip(problem.grid.shape, problem.grid.lengths, strict=True)


def _filling(problem: _Problem) -> float:
    """Height to which the gas fills the potential, if it has no kinetic energy."""
    g, p = problem.coupling, problem.power
    depth = problem.holding - problem.holding.min()
    if g <= 0:
        return float(np.sqrt(np.median(depth)))
    low, high = 0.0, float(depth.max()) + g
    for _ in range(100):
        mu = (low + high) / 2
        if float(np.sum((np.clip(mu - depth, 0, None) / g) ** (1 / p))) > 1:
            high = mu
        else:
            low = mu
    return float(high)


def _with_vortices(
    hamiltonian: Hamiltonian, problem: _Problem, mu: float, attempt: int
) -> NDArray[Any]:
    """Return an initial state for a gas that turns.

    Some have a regular lattice of vortices with the density of a solid that
    turns, with its centre in a vortex, in a triangle or between two. If there are
    few vortices, half of them have no order, from random numbers.
    """
    grid, rng = problem.grid, np.random.default_rng(attempt)
    x, y = grid.coordinates[:2]
    turning = abs(hamiltonian.rotation)
    depth = problem.holding - problem.holding.min()
    envelope = np.sqrt(np.clip(mu - depth, 0.01 * mu, None)) * np.exp(
        -np.clip(depth / mu - 1, 0, 9)
    )
    noise = rng.standard_normal(grid.shape) + 1j * rng.standard_normal(grid.shape)
    healing = hamiltonian.hbar / np.sqrt(2 * hamiltonian.mass * mu * problem.unit)
    noise = scipy.fft.ifftn(np.exp(-grid.k_squared * healing**2) * scipy.fft.fftn(noise))
    noise /= np.sqrt(np.mean(np.abs(noise) ** 2))
    reach = np.sqrt(float(((x**2 + y**2) * (depth < mu)).max()))
    expected = hamiltonian.mass * turning * reach**2 / hamiltonian.hbar
    random = attempt % 2 == 1 and expected < 40
    state: NDArray[Any] = envelope * (noise if random else 1 + 0.05 * noise)
    if random:
        return state
    spacing = np.sqrt(2 * np.pi * hamiltonian.hbar / (np.sqrt(3) * hamiltonian.mass * turning))
    shift = [(0.0, 0.0), (0.5, 1 / np.sqrt(12)), (0.5, 0.0)][
        (attempt if expected >= 40 else attempt // 2) % 3
    ]
    count = int(reach / spacing) + 2
    for i in range(-2 * count, 2 * count + 1):
        for j in range(-2 * count, 2 * count + 1):
            x0 = spacing * (i + j / 2 + shift[0])
            y0 = spacing * (np.sqrt(0.75) * j + shift[1])
            if np.hypot(x0, y0) < reach:
                away = (x - x0) + 1j * np.sign(hamiltonian.rotation) * (y - y0)
                state = state * away / np.sqrt(np.abs(away) ** 2 + 2 * healing**2)
    return state


def _quartic(factor: float, density: Real, u: NDArray[Any], direction: NDArray[Any]) -> list[float]:
    """Integrals of ``abs(cos * u + sin * direction)**4``, for each power of the sine."""
    other = np.abs(direction) ** 2
    cross = (u.conj() * direction).real
    return [
        factor * float(np.vdot(density, density)),
        factor * float(np.vdot(density, cross)),
        factor * float(np.vdot(density, other) + 2 * np.vdot(cross, cross)) / 3,
        factor * float(np.vdot(other, cross)),
        factor * float(np.vdot(other, other)),
    ]


def _best_turn(
    a: float, b: float, c: float, g: float, p: float, u: NDArray[Any], direction: NDArray[Any]
) -> float:
    """Do the same as :func:`_best_angle` with any power of the density."""

    def slopes(t: float) -> tuple[float, float, float]:
        cos, sin = np.cos(t), np.sin(t)
        new, change = cos * u + sin * direction, cos * direction - sin * u
        density, other = np.abs(new) ** 2, np.abs(change) ** 2
        cross = (new.conj() * change).real
        pressure = g * density**p
        bend = 2 * p * pressure * cross**2 / np.maximum(density, 1e-300)
        energy = a * cos**2 + 2 * b * sin * cos + c * sin**2 + np.sum(pressure * density) / (1 + p)
        first = 2 * b * np.cos(2 * t) + (c - a) * np.sin(2 * t) + 2 * np.sum(pressure * cross)
        second = -4 * b * np.sin(2 * t) + 2 * (c - a) * np.cos(2 * t)
        second += 2 * np.sum(pressure * (other - density) + bend)
        return float(energy), float(first), float(second)

    lowest, slope, curvature = slopes(0.0)
    angle = float(np.clip(-slope / curvature if curvature > 0 else 0.3, -0.3, 0.3))
    for _ in range(12):
        energy, first, second = slopes(angle)
        if energy > lowest + 1e-13 * abs(lowest):
            angle /= 3
        elif abs(first) < 1e-3 * abs(slope) or second <= 0:
            break
        else:
            angle = float(np.clip(angle - first / second, -0.6, 0.6))
    return angle


def _best_angle(a: float, b: float, c: float, quartic: list[float]) -> float:
    """Minimise the energy of ``cos(t) * u + sin(t) * d`` over ``t``.

    ``a``, ``b`` and ``c`` are the matrix elements of the linear part, and
    ``quartic`` the integrals of the interaction.
    """
    weights = np.array(quartic) * [1, 4, 6, 4, 1]
    powers = np.arange(5)

    def energy(t: Real) -> Real:
        cos, sin = np.cos(t), np.sin(t)
        value: Real = a * cos**2 + 2 * b * sin * cos + c * sin**2
        for j in powers:
            value = value + weights[j] * cos ** (4 - j) * sin**j
        return value

    def derivatives(t: float) -> tuple[float, float]:
        cos, sin = np.cos(t), np.sin(t)
        # With p(cos, sin) homogeneous: d/dt = cos * p_sin - sin * p_cos.
        q = np.array([a, 2 * b, c])
        first = _rotate(q)
        second = _rotate(first)
        first4 = _rotate(weights)
        second4 = _rotate(first4)

        def value(p: Real) -> float:
            n = len(p) - 1
            return float(sum(p[j] * cos ** (n - j) * sin**j for j in range(n + 1)))

        return value(first) + value(first4), value(second) + value(second4)

    slope, curvature = derivatives(0.0)
    angle = -slope / curvature if curvature > 0 else np.inf
    if abs(angle) > 0.3:
        samples = np.linspace(-np.pi / 2, np.pi / 2, 721)
        angle = float(samples[np.argmin(energy(samples))])
    for _ in range(4):
        slope, curvature = derivatives(angle)
        if curvature <= 0:
            break
        angle -= slope / curvature
    return float(angle)


def _rotate(p: Real) -> Real:
    """Differentiate ``sum(p[j] * cos**(n - j) * sin**j)`` in the same basis."""
    n = len(p) - 1
    result = np.zeros(n + 1)
    for j in range(n + 1):
        if j > 0:
            result[j - 1] += j * p[j]
        if j < n:
            result[j + 1] -= (n - j) * p[j]
    return result


def eigenstates(
    hamiltonian: Hamiltonian,
    count: int,
    *,
    tol: float = 1e-7,
    max_iterations: int = 2000,
) -> tuple[Real, Real]:
    """Lowest energies and states of a linear Hamiltonian.

    Uses LOBPCG with a kinetic preconditioner, so the Hamiltonian is only
    applied and never stored. The error of the energies goes as the square of
    ``tol``.

    Parameters
    ----------
    hamiltonian
        System, with a static potential and no interaction.
    count
        Number of states.
    tol
        Residual at which to stop, relative to the highest energy found,
        measured from the minimum of the potential.
    max_iterations
        Iterations before giving up.

    Returns
    -------
    energies
        Energies in increasing order.
    states
        Real and orthonormal states, one per row of the first axis.

    Raises
    ------
    ConvergenceError
        If a residual is above ``tol`` after ``max_iterations``.
    """
    _check(tol, max_iterations)
    if hamiltonian.interaction:
        raise ValueError("eigenstates needs interaction = 0; use ground_state")
    if hamiltonian.rotation:
        raise ValueError("eigenstates needs rotation = 0")
    problem, grid = _Problem(hamiltonian), hamiltonian.grid
    # Extra states speed up the convergence of the highest wanted ones.
    block = count + max(2, count // 2)
    if count < 1 or 5 * block > grid.size:
        raise ValueError(f"cannot find {count} states on a grid of {grid.size} points")

    def on_columns(function: object, x: Real) -> Real:
        rows = x.T.reshape(-1, *grid.shape)
        result: Real = function(rows).reshape(len(rows), -1).T  # type: ignore[operator]
        return result

    noise = np.random.default_rng(0).standard_normal((grid.size, block))
    cutoff = float(np.sort(hamiltonian.kinetic, axis=None)[2 * block]) / problem.unit
    x = on_columns(lambda u: problem.filter(1 / (1 + problem.kinetic / cutoff) ** 2, u), noise)

    def smooth(u: Real) -> Real:
        return problem.filter(1 / (problem.kinetic + cutoff), u)

    size = (grid.size, grid.size)
    residual = np.inf
    done = 0
    while done < max_iterations:
        with warnings.catch_warnings():
            # LOBPCG warns when it stops early. The residual is checked below.
            warnings.simplefilter("ignore", UserWarning)
            values, x = scipy.sparse.linalg.lobpcg(
                scipy.sparse.linalg.LinearOperator(
                    size,
                    matvec=lambda v: on_columns(problem.linear, v.reshape(-1, 1)),
                    matmat=lambda v: on_columns(problem.linear, v),
                    dtype=np.float64,
                ),
                x,
                M=scipy.sparse.linalg.LinearOperator(
                    size,
                    matvec=lambda v: on_columns(smooth, v.reshape(-1, 1)),
                    matmat=lambda v: on_columns(smooth, v),
                    dtype=np.float64,
                ),
                tol=1e-14,
                maxiter=min(40, max_iterations - done),
                largest=False,
            )
        done += min(40, max_iterations - done)
        order = np.argsort(values)
        values, x = values[order], x[:, order]
        wanted = x[:, :count]
        errors = on_columns(problem.linear, wanted) - values[:count] * wanted
        residual = float(np.linalg.norm(errors, axis=0).max()) / (1 + float(values[count - 1]))
        if residual <= tol:
            states = wanted.T.reshape(count, *grid.shape) / np.sqrt(grid.cell_volume)
            return values[:count] * problem.unit + problem.offset, states
    raise ConvergenceError(
        f"relative residual {residual:.1e} after {max_iterations} iterations, above tol = {tol:.1e}"
    )
