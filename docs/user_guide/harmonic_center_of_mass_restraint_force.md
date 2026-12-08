# HarmonicCenterOfMassRestraintForce {#harmonic_center_of_mass_restraint_force}

[TOC]

## Purpose

`apocharmm.HarmonicCenterOfMassRestraintForce` reproduces CHARMM `CONS HMCM`:
a harmonic restraint on the geometric or mass-weighted center of one nonempty
atom selection. It is appropriate when a group center should remain at a
reference position or on a shell at a reference distance from that position.
Use [HarmonicRestraintForce](@ref harmonic_restraint_force) instead when
individual atoms should remain near independent absolute Cartesian references.
The energy is given under Scientific Explanation.

CHARMM's options map as follows. `FORCe k` is `setForceConstant(k)`, and
`RDISt r0` is `setReferenceDistance(r0)`. `WEIGhting` or `MASS` is
`setMassWeighting(True)`. `REFX`, `REFY`, and `REFZ` are the components of
the `reference_position` argument of `setReferencePosition()`, and a
component that the CHARMM command omits is a zero in its `reference_mask`
argument. One restraint object corresponds to one
`CONS HMCM` command, so subscribe one object per restrained group.

## Restrictions

- `CONS HMCR`, the restraint between two group centers, is not implemented.
- The center is built from the raw coordinates, without unwrapping or
  minimum-image displacement (see Behavior and Limitations).
- The restraint is not part of the virial, so it does not enter the pressure.
- From Python, the center sums, the force, and the energy value are evaluated
  in single precision.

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

restraint = apo.HarmonicCenterOfMassRestraintForce(psf)
restraint.setSelection(selection)
restraint.setReferencePosition((1.41, 1.41, 1.41))
restraint.setMassWeighting(True)
restraint.setForceConstant(1.0)

force_manager = context.getForceManager()
force_manager.subscribe(restraint)

context.calculatePotentialEnergy()

force_manager.unsubscribe(restraint)
restraint.close()
```

The restraint copies the PSF masses at construction, and
`setMassWeighting(True)` weights the center with them, like CHARMM's `WEIG`
or `MASS` keyword, so this example restrains the selected mass-weighted center
toward the reference position; `setMasses()` instead replaces the stored
masses and enables weighting in one call. The total potential energy can also
contain ordinary force-field terms.

## Construction and Required State

`HarmonicCenterOfMassRestraintForce(psf)` requires a PSF with a positive atom
count and exactly one finite mass per atom. It copies the count, which is fixed
for the object's lifetime, and the masses; it keeps no reference to the PSF.
The defaults are:

- every atom is selected;
- selected weights are uniform;
- the stored masses are the copied PSF masses, which mass weighting uses, like
  CHARMM's `WEIG` or `MASS` keyword;
- mass weighting is disabled;
- the force constant is zero;
- the reference position is `(0, 0, 0)`;
- all three reference-mask components are active;
- the reference distance is zero;
- box dimensions are unset at `(0, 0, 0)`;
- the output energy term is named `hmcm`.

Force evaluation does not require box dimensions, because CHARMM's `CONS HMCM`
never reads the unit cell.

The normal order is:

1. construct the restraint from the PSF of the manager's system;
2. set the selection, reference position, optional mask and distance, weighting,
   and force constant;
3. set the context or manager box dimensions;
4. subscribe the restraint;
5. let `CharmmContext` or an integrator drive force calculation;
6. unsubscribe before closing the restraint.

## Data and Units

For a system of `N` atoms:

| Quantity | Python | Meaning and units |
|---|---|---|
| Selection | `AtomSelection` | Nonempty zero-based atom membership; dimensionless |
| Force constant | `float()`-convertible object | Finite `k` of either sign, kcal mol^-1 angstrom^-2 |
| Reference position | Iterable of 3 `float()`-convertible values | `[x, y, z]`, angstroms |
| Reference mask | `None` or iterable of 3 `int()`-convertible values | `[x, y, z]`, each 0 or 1; dimensionless |
| Reference distance | `float()`-convertible object | Finite `r0` of either sign, angstroms |
| Masses | Iterable of `N` `float()`-convertible values | Finite values of either sign with a finite nonzero selected total, normally atomic mass units |
| Box | Supplied through `CharmmContext` or `ForceManager` | Orthorhombic `[x, y, z]` lengths, angstroms; stored but not used in evaluation |

The mask is the optional second argument of `setReferencePosition()`. `None`
activates all three components, and at least one component must stay active.
The energy is reported under the `hmcm` term in kilocalories per mole.

As in CHARMM, the force constant, the reference distance, and the masses may
have either sign, provided the selected total weight is finite and nonzero.

The force constant is not mass-normalized: masses define only the normalized
center. Multiplying all selected masses by the same nonzero factor leaves the
center, energy, and forces unchanged. Individual zero or negative masses are
accepted, but the selected total must be finite and nonzero, and every weight
fraction finite, whenever mass weighting is enabled.

## Behavior and Limitations

The center uses the raw coordinates the restraint receives. `CharmmContext`
recenters every bond-connected group whose center leaves the half box, so a
selection spanning several groups, or a reference position outside the
centered cell, can see its raw center move by a box length, as CHARMM's image
centering can. Keep such selections within one group or choose the reference
accordingly. Reference positions are not wrapped or rescaled when box
dimensions change.

A zero force constant is a complete no-op.

At exactly zero displacement the gradient is zero. CHARMM divides by zero there
when the reference distance is nonzero.

From Python, the center sums and the total weight are formed in single
precision, so masses that nearly cancel can lose their total to rounding.

## Scientific Explanation

The restraint reproduces CHARMM `CONS HMCM` (`ecmcns` in
`source/energy/ecnstr.F90`). Let `S` be the selected atoms. The weight of atom
`i` is one when mass weighting is disabled and its configured mass `m_i` when
mass weighting is enabled. As in CHARMM, the center is built from the raw
coordinates, without unwrapping:

```text
W = sum over i in S of w_i
C = (1 / W) * sum over i in S of w_i * r_i
```

The three-element reference mask controls which Cartesian components
participate. Active components of the raw displacement `C - R` from the
reference position `R` are kept, and inactive components are set to zero. Let
`d` be that masked displacement, `s = |d|`, and `r0` the reference distance.
The implemented energy and the gradient of atom `i` are:

```text
U_hmcm = k * (s - r0)^2
gradient_i = w_i * (d * 2 * k / W * (s - r0) / s)
```

Both follow CHARMM's operation order, and there is no factor of one half. With
`r0 = 0`, the energy is `k * s^2` and the gradient is `w_i * 2 * k * d / W`. At
`s = 0`, the gradient is zero. CHARMM also gives zero there when `r0 = 0`, but
divides by zero otherwise.

apoCHARMM stores this potential gradient in the force array and subtracts it in
the integration path. The physical restoring force therefore has the opposite
sign. The restraint energy is accumulated under the tag `hmcm`. CHARMM evaluates
`CONS HMCM` after it forms its internal virial, so the restraint contributes no
virial.

## Related Pages

- [Atom Selection and Atom References](@ref atom_selection) defines the
  selected atom set.
- [ForceManager](@ref force_manager) evaluates subscribed restraints with the
  other forces.
- [CharmmContext](@ref charmm_context) owns molecular state and drives force
  calculation.
- [HarmonicRestraintForce](@ref harmonic_restraint_force) restrains individual
  atoms to absolute Cartesian reference positions.

## Reference

- Python:
  [apocharmm.HarmonicCenterOfMassRestraintForce](@ref python_harmonic_center_of_mass_restraint_force),
  [apocharmm.ForceManager](@ref python_force_manager), and
  [apocharmm.AtomSelection](@ref python_atom_selection).
- The native template, its kernels, the C ABI, and errors:
  [HarmonicCenterOfMassRestraintForce Internals](@ref harmonic_center_of_mass_restraint_force_internals).
