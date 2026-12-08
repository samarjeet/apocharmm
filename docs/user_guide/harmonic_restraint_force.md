# HarmonicRestraintForce {#harmonic_restraint_force}

[TOC]

## Purpose

`apocharmm.HarmonicRestraintForce` applies absolute Cartesian harmonic
restraints to individual atoms. It is appropriate when selected atoms should
remain near fixed reference positions rather than near another atom, a group
center, or a periodically imaged location. It reproduces CHARMM's
`CONS HARM ABSOLUTE`; the energy and its options are given under Scientific
Explanation.

CHARMM's options map as follows. `FORCE k` is `setForceConstant(k)`, and
`WEIGhting` (per-atom constants from the weighting array) is
`setForceConstants()`. `MASS` is `setMasses()` with the atomic masses; without
it, keep every weight at one. `EXPOnent` is `setExponent()`, and `XSCAle`,
`YSCAle`, and `ZSCAle` are `setScaleFactors()`. The caller supplies the
reference positions, which CHARMM takes from the main or comparison set. One
restraint object corresponds to one CHARMM restraint set, so subscribe one
object per set when sets differ in exponent or scale factors.

## Restrictions

- `BESTfit`, `RELAtive`, and the PCA restraint types are not implemented.
- Displacements are not minimum-image wrapped: the restraint compares current
  and reference coordinates directly.
- The restraint is not part of the virial, so it does not enter the pressure.
- From Python, the forces and per-atom energies are evaluated in single
  precision.

## Quick Start

This example uses repository test data and assumes it is run from the
repository root.

```{.py}
import apocharmm as apo

parameters = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf("test/data/nacl_pair.psf")
coordinates = apo.CharmmCrd("test/data/nacl_pair.cor")

context = apo.CharmmContext(psf, parameters)
context.setBoxDimensions((50.0, 50.0, 50.0))
context.setCoordinates(coordinates)

selector = apo.AtomSelector(psf)
selection = selector.select("all")

restraint = apo.HarmonicRestraintForce(psf)
restraint.setSelection(selection)
restraint.setReferenceCoordinates(coordinates.getCoordinates())
restraint.setMasses(psf.getMasses())
restraint.setForceConstant(10.0)

force_manager = context.getForceManager()
force_manager.subscribe(restraint)

context.calculatePotentialEnergy()

force_manager.unsubscribe(restraint)
restraint.close()
```

Because the current and reference coordinates are identical in this example,
the harmonic contribution is zero. The total potential energy can still
contain the ordinary force-field terms.

## Construction and Required State

`HarmonicRestraintForce(psf)` requires a PSF with a positive atom count. It
copies only that count, which is fixed for the object's lifetime. PSF masses
are not read; `setMasses()` supplies them for CHARMM's `MASS` option. The
defaults are:

- every atom is selected;
- every force constant is zero;
- every reference position is `(0, 0, 0)`;
- every per-atom weight is one;
- the exponent is two and every scale factor is one;
- stored box dimensions are `(0, 0, 0)`;
- the output energy term is named `harm`.

The normal order is:

1. construct the restraint from the PSF of the manager's system;
2. set selection, references, masses, and force constants, and optionally the
   exponent and scale factors;
3. subscribe the restraint;
4. let `CharmmContext` or an integrator drive force calculation;
5. unsubscribe before closing the restraint.

## Data and Units

For a system of `N` atoms:

| Quantity | Python | Meaning and units |
|---|---|---|
| Selection | `AtomSelection` | Zero-based, dimensionless atom membership |
| Force constants | Iterable of `N` float-convertible values | Per-atom `k_i` |
| References | `N` iterables of length 3 | `[x, y, z]` in angstroms |
| Masses or weights | Iterable of `N` float-convertible values | Normally atomic mass units |
| Exponent | `int` fitting C `int` | Dimensionless `n` |
| Scale factors | Iterable of 3 float-convertible values | Dimensionless `[sx, sy, sz]` |
| Box | Iterable of 3 float-convertible values | `[x, y, z]` lengths in angstroms |

The energy is reported under the `harm` term in kilocalories per mole.

The implemented energy contains the product `k_i * m_i`. With unit scale
factors and `m_i` in atomic mass units, use `k_i` in kilocalories per mole
per angstrom to the power `n` per atomic mass unit. With every weight set to
one and `n = 2`, the numerical behavior is the ordinary per-atom harmonic
expression with `k_i` in kilocalories per mole per square angstrom.

As in CHARMM, per-atom force constants and masses must be finite and may have
either sign. The scalar force constant must be finite and non-negative:
CHARMM replaces a negative `FORCE` value with zero and warns, and
`setForceConstant()` rejects it instead. Zero is accepted for any constant or
mass and disables that atom's contribution. Every integer exponent is
accepted. Scale factors must be finite and may be zero or negative; a zero
factor removes that axis. Reference coordinates must be finite. Box lengths
must be finite and strictly positive.

## Behavior and Limitations

Changing the selection zeros constants for newly unselected atoms. Expanding
the selection does not restore old constants; set the scalar or per-atom
constants again.

An atom whose force constant and mass or weight have a nonzero product ties the
system to absolute positions. The integrators of a context whose manager holds
such a restraint then remove no center-of-mass motion and keep it in their
degrees of freedom (see [CUDA Integrators](@ref cuda_integrators)).

The restraint is left out of the virial because CHARMM evaluates absolute
`CONS HARM` restraints after it forms its internal virial, so they reach only
the external virial, which apoCHARMM does not implement.

Box dimensions are stored but are not read by the current kernel. Box changes
do not rescale references, and displacements are not minimum-image wrapped.

## Related Examples

- [Harmonic Positional Restraints](@ref example_cons_harm) restrains both ions
  of a sodium chloride pair and raises the force constant step by step.
- [DYNA Energy Output](@ref example_dyna_subscriber) restrains one oxygen and
  shows the restraint energy in the `CONSTR>` line of the `DYNA` blocks.

## Scientific Explanation

For atom `i`, let `(x_i, y_i, z_i)` be the current Cartesian position and
`(x0_i, y0_i, z0_i)` be the absolute reference position. Define the
displacement components as:

```text
dx_i = x_i - x0_i
dy_i = y_i - y0_i
dz_i = z_i - z0_i
```

The restraint reproduces CHARMM `CONS HARM ABSOLUTE` (`ECNST1` in
`source/energy/ecnstr.F90`). With the per-atom force constant `k_i`, the
configured mass or weight `m_i`, one exponent `n`, and three scale factors
`(sx, sy, sz)`, define:

```text
C_i = k_i * m_i
S_i = sx * dx_i * dx_i + sy * dy_i * dy_i + sz * dz_i * dz_i
```

Atoms with `C_i = 0` are skipped. Every other atom contributes the energy
`E_i` and the gradient factor `D_i` of CHARMM's branch for `n`:

```text
n == 2:   E_i = C_i * S_i              D_i = 2 * C_i
n == 4:   E_i = C_i * S_i * S_i        D_i = C_i * 4 * S_i
n == 3:   E_i = C_i * S_i * sqrt(S_i)  D_i = C_i * 3 * sqrt(S_i)
n == 1:   E_i = C_i * sqrt(S_i)        D_i = C_i / sqrt(S_i) if S_i > 1e-12,
                                       otherwise 0
n <= 0:   E_i = 0                      D_i = 0
other n:  P_i = C_i * S_i^((n - 4) / 2)
          E_i = P_i * S_i * S_i        D_i = P_i * n * S_i

U_harm = sum over atoms of E_i
```

With the defaults `n = 2` and unit scale factors, this is
`U_harm = sum k_i * m_i * (dx_i^2 + dy_i^2 + dz_i^2)`. As in CHARMM, there
is no factor of one half.

The values accumulated into apoCHARMM's force array are the
potential-gradient components:

```text
gradient_x_i = dx_i * D_i * sx
gradient_y_i = dy_i * D_i * sy
gradient_z_i = dz_i * D_i * sz
```

apoCHARMM integration code subtracts this stored potential gradient. The
physical restoring-force components therefore have the opposite signs.

Selection is implemented through the per-atom force constants. Unselected
atoms have `k_i=0`.

## Related Pages

- [Atom Selection and Atom References](@ref atom_selection) defines the
  selected atom set.
- [ForceManager](@ref force_manager) evaluates subscribed restraints with the
  other forces.
- [CharmmContext](@ref charmm_context) owns molecular state and drives force
  calculation.
- [HarmonicCenterOfMassRestraintForce](@ref harmonic_center_of_mass_restraint_force)
  restrains a selected group center rather than each atom independently.

## Reference

- Python: [apocharmm.HarmonicRestraintForce](@ref python_harmonic_restraint_force),
  [apocharmm.ForceManager](@ref python_force_manager), and
  [apocharmm.AtomSelection](@ref python_atom_selection).
- The native template, its storage and kernel, the C ABI, and errors:
  [HarmonicRestraintForce Internals](@ref harmonic_restraint_force_internals).
