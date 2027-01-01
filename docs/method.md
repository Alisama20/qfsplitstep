# Method

The library solves

```math
i\hbar\,\partial_t\psi = \left[-\frac{\hbar^2}{2m}\nabla^2 + V(\mathbf r, t) + g\,|\psi|^{2p} - \Omega L_z\right]\psi
```

on a uniform periodic grid, with $\int|\psi|^2 = 1$. It is the Schrödinger equation for $g = 0$ and the Gross-Pitaevskii equation otherwise. The power $p$ is 1 and the rotation $\Omega$ is 0 if nothing else is said.

## Evolution

One step of order 2 (Strang splitting) is

1. $`\psi \leftarrow e^{-i(V + g|\psi|^2)\,dt/2\hbar}\,\psi`$
2. $`\hat\psi \leftarrow e^{-i\hbar k^2\,dt/2m}\,\hat\psi`$, in Fourier space
3. step 1 again, with the potential at $t + dt$ and the new density.

Steps 1 and 3 are exact for the interaction, because they do not change $|\psi|^2$. The kinetic step is exact for every wavenumber of the grid. The only error in time comes from $T$ and $V$ not commuting, and it goes as $dt^2$.

Order 4 chains three of these steps with sizes $`a\,dt`$, $`(1 - 2a)\,dt`$ and $`a\,dt`$, where $a = 1/(2 - 2^{1/3})$. The middle one goes backwards in time. It costs three times as much per step, and pays off when the error must be small.

An absorber $W \ge 0$ adds $-iW$ to the Hamiltonian. It is applied in two halves, before and after the whole step, so with order 4 the absorption itself is still of order 2.

### Choosing the grid and the time step

- The largest wavenumber on the grid is $\pi/dx$. It must exceed the largest one in the state, including the speed it gains by falling in the potential.
- The method is stable for any $dt$ without interaction, but not accurate. As a first guess, keep $`dt\,(V_\text{max} - V_\text{min})/\hbar`$ below 1 where the state lives, then halve $dt$ and compare.
- With interaction, keep the phase of the fastest wave of the grid, $`\hbar k_\text{max}^2\,dt/2m`$, below $\pi$. Above it a numerical resonance makes noise grow (Weideman and Herbst, 1986). In two and three dimensions $`k_\text{max}^2`$ is the sum of the squares along each axis. With a rotation the gas moves at $\Omega R$ against the waves, and $`\Omega R\,k_\text{max}\,dt`$ is added to the phase. `Hamiltonian.longest_step` gives this limit, and `evolve` warns above it. With order 4 the longest substep is 1.7 times the step, so the limit is that much lower.

## Rotation

With `rotation` everything is seen from axes that turn with angular velocity $\Omega$ about z. It adds $-\Omega L_z$, with $L_z = x\,p_y - y\,p_x$. This term is not diagonal in real space nor in Fourier space, but $`x\,p_y`$ and $`y\,p_x`$ are diagonal after a transform along one axis.

The kinetic term and the rotation are done together, with no error for any step (Bader, 2018). With $\theta = \Omega\,dt$ and $s = \hbar\,dt/m$ there are three products:

1. $`\psi \leftarrow \exp\!\left[-i\left(\dfrac{s}{1 + \cos\theta}\,\dfrac{k_x^2}{2} + \tan\dfrac{\theta}{2}\; y\,k_x\right)\right]\psi`$, after a transform along x
2. $`\psi \leftarrow \exp\!\left[-i\left(s\cos\theta\,\dfrac{k_y^2}{2} - \sin\theta\; x\,k_y + s\,\dfrac{k_z^2}{2}\right)\right]\psi`$, after a transform along y and z
3. the first one again.

The terms with $`y\,k_x`$ and $`x\,k_y`$ move each row of the grid along itself, and three of these shears are a rotation. So the only error is still the one between the potential and the rest, and the orders 2 and 4 stay. A step costs about 1.5 times one without rotation.

The box does not turn well at its corners, because it repeats itself. The state must be far from them.

## Other powers of the density

Two atoms that collide give $p = 1$. Other powers are good approximations for other systems:

- **A thick disc of gas, $p = 2/3$.** If the interaction decides the shape along z, the layers do the same and the height of the gas grows with its density. The integral along z gives a chemical potential $`\left(\tfrac{3}{4}\,g N n\,\omega_z\sqrt{m/2}\right)^{2/3}`$, where $n = |\psi|^2$. `trapped_gas(..., disc="thick")` uses it.
- **Bosons that cannot cross in one dimension, $p = 2$**, with $`g = (\pi\hbar N)^2/2m`$ (Kolomeisky et al., 2000). It is good for the density, and not for interference.
- **Fermions with the strongest interaction, $p = 2/3$** in three dimensions.

## Ground states

`ground_state` minimises the energy on the sphere $\int|\psi|^2 = 1$ with a preconditioned conjugate gradient, following Antoine, Levitt and Tang (2017). The preconditioner combines $1/(\alpha + T)$ and $1/(\alpha + V + |g||\psi|^2)$, where $\alpha$ is the energy scale of the current state. The minimum along each direction is found exactly up to rounding, because the energy there is a polynomial in the sine and cosine of one angle.

With $p \neq 1$ it is not a polynomial, and the minimum comes from Newton's method.

With a rotation the state is complex, and many states with other vortices cannot lower their energy with small changes. `ground_state` starts from several ones and keeps the best: lattices with the density of vortices of a solid that turns, $`m\Omega/\pi\hbar`$, with their centre in three places, and random states if the gas has few vortices. If the grid is fine enough, it compares them on one with half of the points. It can still miss the best state, but the difference of energy is small: with an interaction of 500, the worst of six starts was 0.2 % above the best.

Evolution in imaginary time is the usual alternative. Its result depends on the time step, and this one does not.

Without interaction the error of the energy goes as the square of the residual. With interaction the same holds for the energy, but the error of the chemical potential goes as the residual itself.

## Bound states

`eigenstates` uses LOBPCG from SciPy with a preconditioner $1/(c + T)$, where $c$ is a constant. It only needs products $H\psi$, computed with the FFT, so memory grows as the number of grid points and not as its square. A few extra states are computed to help the last ones converge.

If the potential does not confine, the states above its edge are those of the periodic box, not physical ones.

## Vortices

The phase turns once around a vortex. `find_vortices` adds the change of the phase around each cell of the grid, and then finds the zero of the state with Newton's method on its series of plane waves. So the place of a vortex is as precise as the state, and not as the grid.

Outside the gas there are also vortices, where almost nothing is left. They are not counted.

## Real atoms

`trapped_gas` uses SI units and chooses the box and the grid. The box has the radius of the gas without kinetic energy, with the centrifugal force, and a margin for its tail. The points follow two lengths: the size of a vortex in the centre, and the wavelength of the edge, which moves at $\Omega R$. `fineness` changes the number of points, to check that the result does not depend on it.

The scattering lengths are 100.4 (rubidium 87, van Kempen et al., 2002), 54.54 (sodium 23, Knoop et al., 2011) and 142.0 Bohr radii (metastable helium 4, Moal et al., 2006).

## References

- G. Strang, *On the construction and comparison of difference schemes*, SIAM J. Numer. Anal. 5, 506 (1968).
- M. D. Feit, J. A. Fleck and A. Steiger, *Solution of the Schrödinger equation by a spectral method*, J. Comput. Phys. 47, 412 (1982).
- H. Yoshida, *Construction of higher order symplectic integrators*, Phys. Lett. A 150, 262 (1990).
- A. V. Knyazev, *Toward the optimal preconditioned eigensolver: locally optimal block preconditioned conjugate gradient method*, SIAM J. Sci. Comput. 23, 517 (2001).
- X. Antoine, A. Levitt and Q. Tang, *Efficient spectral computation of the stationary states of rotating Bose-Einstein condensates by preconditioned nonlinear conjugate gradient methods*, J. Comput. Phys. 343, 92 (2017).
- J. A. C. Weideman and B. M. Herbst, *Split-step methods for the solution of the nonlinear Schrödinger equation*, SIAM J. Numer. Anal. 23, 485 (1986).
- P. Bader, *Fourier-splitting methods for the dynamics of rotating Bose-Einstein condensates*, J. Comput. Appl. Math. 336, 267 (2018).
- E. B. Kolomeisky, T. J. Newman, J. P. Straley and X. Qi, *Low-dimensional Bose liquids: beyond the Gross-Pitaevskii approximation*, Phys. Rev. Lett. 85, 1146 (2000).
- E. G. M. van Kempen, S. J. J. M. F. Kokkelmans, D. J. Heinzen and B. J. Verhaar, *Interisotope determination of ultracold rubidium interactions from three high-precision experiments*, Phys. Rev. Lett. 88, 093201 (2002).
- S. Knoop et al., *Feshbach spectroscopy and analysis of the interaction potentials of ultracold sodium*, Phys. Rev. A 83, 042704 (2011).
- S. Moal et al., *Accurate determination of the scattering length of metastable helium atoms using dark resonances between atoms and exotic molecules*, Phys. Rev. Lett. 96, 023203 (2006).
