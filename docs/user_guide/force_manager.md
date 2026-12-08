# ForceManager {#force_manager}

[TOC]

## Purpose

`apocharmm.ForceManager` computes the forces of a system: the bonded terms, the
direct-space nonbonded terms, the reciprocal-space part of particle-mesh Ewald,
and any subscribed forces such as restraints. It holds the nonbonded settings
and, after an evaluation, reports the aggregate potential energy, the forces,
and the virial.

Most scripts get the manager from a context with
`CharmmContext.getForceManager()`. A manager can also be built first and passed
to `CharmmContext(force_manager)`. Either way, forces are evaluated through the
context, for example with `calculatePotentialEnergy()` or by an integrator.

## Restrictions

- The periodic boundary condition is `P1` or `P21`. `UNSET` is an invalid
  sentinel, not an aperiodic calculation.
- The pair-list cutoff must be positive and no greater than half the X box
  length.
- Switching starts at `ctonnb` and ends at `ctofnb`. Initialization and every
  rebuild after a change require `ctonnb < ctofnb < cutoff`; the setters do
  not check the order, so the three values can be changed in any order before
  the next force calculation.
- The aggregate energy is updated only by a calculation that requests energy;
  otherwise the previous value remains and is stale.

## Quick Start

This example builds the manager explicitly. The default path through
`CharmmContext(psf, parameters)` and `getForceManager()` is shown on the
[CharmmContext](@ref charmm_context) page.

```{.py}
from pathlib import Path

import apocharmm as apo

parameters = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf("test/data/waterbox.psf")
coordinates = apo.CharmmCrd("test/data/waterbox.crd")

force_manager = apo.ForceManager(psf, parameters)
force_manager.setBoxDimensions((50.0, 50.0, 50.0))

context = apo.CharmmContext(force_manager)
context.setCoordinates(coordinates)
context.calculatePotentialEnergy(print_energy=True)

assert force_manager.isInitialized()
```

Run this example from the repository root. Constructing the context with the
complete manager initializes the force backends. The final call computes
force, potential-energy, and virial state and prints a CHARMM-style energy
table.

## Construction and Required State

`ForceManager(psf, parameters)` keeps both objects but leaves the manager
uninitialized. The defaults are:

| Setting | Default | Unit or meaning |
|---|---:|---|
| Box | sentinel values near `-9999.9999` | not configured |
| Kappa | `0.34` | inverse angstroms |
| Pair-list cutoff | `14.0` | angstroms |
| `ctonnb` | `10.0` | switching onset (CHARMM CTONNB), angstroms |
| `ctofnb` | `12.0` | switching cutoff (CHARMM CTOFNB), angstroms |
| FFT grid | `(-1, -1, -1)` | automatic selection |
| PME spline order | `4` | dimensionless |
| PBC | `PeriodicBoundaryCondition.P1` | translational periodicity |
| VDW model | `VdwType.VFSW` | native model code `3` |
| Energy printing | disabled | standard output side effect |

Before initialization, provide:

1. a PSF;
2. a parameter set;
3. exactly three finite positive box dimensions; and
4. a positive pair-list cutoff no greater than half the X box length.

When any FFT dimension remains non-positive, initialization selects an even
dimension based on the corresponding box length, with a minimum of two.

The settings can be changed at any time. On an initialized manager, a change of
the parameters (through `CharmmContext.setPrm()`), the periodic boundary
condition, kappa, a cutoff or switching distance, the FFT grid, the spline
order, or the van der Waals model marks the affected forces, which are rebuilt
before the next force calculation. Making the
settings before initialization builds the forces only once.

## Data and Units

| Quantity | Representation | Unit |
|---|---|---|
| Box | three values, `[x, y, z]` | angstroms |
| Kappa | scalar | inverse angstroms |
| Cutoff and switching distances | scalar | angstroms |
| FFT dimensions | three integers | dimensionless grid points |
| PME spline order | integer | dimensionless |
| Potential energy | one value | kilocalories per mole |
| Forces | one `[fx, fy, fz]` row per atom | kilocalories per mole per angstrom |
| Virial | three rows of three values | kilocalories per mole |

`getPotentialEnergy()` returns the aggregate potential energy of the last
energy-requesting calculation. `getForces()` returns the physical force, the
negative of the potential-energy gradient, as one `[fx, fy, fz]` row per atom.
`getVirial()` returns the nine virial components as three rows in row-major
`xx, xy, xz, yx, yy, yz, zx, zy, zz` order.

The bonded, direct-space, and subscribed contributions to the aggregate virial
follow the convention of CHARMM's internal virial,
`W_ab = -sum_i r_i,a * g_i,b` for positions `r` and potential-energy gradients
`g`, with periodic shift terms where a force records them. The
[HarmonicRestraintForce](@ref harmonic_restraint_force),
[HarmonicCenterOfMassRestraintForce](@ref harmonic_center_of_mass_restraint_force),
and [GeometricRestraintForce](@ref geometric_restraint_force) restraints are
left out of the virial. For `P21`, the reciprocal contribution is divided by two
before the sum.

## Behavior and Limitations

`subscribe()` adds a force such as a restraint, and `unsubscribe()` removes it.
A subscribed force is evaluated with every later force calculation.

When an evaluation does not request energy, the previous aggregate energy
remains observable and is stale; the same holds for the virial when it is not
requested.

In the CHARMM energy tables, the restraint energies appear in CHARMM's lines:
the harmonic and distance restraints under `CONSTR>`, the center-of-mass
restraint under `RESTR>`, and the geometric restraint under `MMFP>`. Any other
subscribed force is reported as `USER`.

While a subscribed [HarmonicRestraintForce](@ref harmonic_restraint_force) has
an atom whose force constant and mass or weight have a nonzero product, it
holds the system in place, and the integrators remove no center-of-mass
motion.

`setPrintEnergyDecomposition()` turns the native energy-decomposition printing
on or off.

## Related Examples

- [Energy Evaluation](@ref example_energy) evaluates the energy through the
  context's own manager.
- [Geometric Restraints](@ref example_geometric_restraint) subscribes a
  restraint and reads the aggregate energy and forces with
  `getPotentialEnergy()` and `getForces()`.
- [Harmonic Positional Restraints](@ref example_cons_harm) and
  [Distance Restraints](@ref example_distance_restraint) subscribe restraints
  for dynamics.

## Related Pages

- [CharmmContext](@ref charmm_context) owns the molecular state and drives
  initialization and force calculation.
- [CharmmPsf](@ref charmm_psf) supplies the atoms, topology, masses, charges,
  exclusions, and constraints.
- [CharmmParameters](@ref charmm_parameters) supplies the bonded and nonbonded
  parameters.
- [GeometricRestraintForce](@ref geometric_restraint_force),
  [HarmonicRestraintForce](@ref harmonic_restraint_force),
  [HarmonicCenterOfMassRestraintForce](@ref harmonic_center_of_mass_restraint_force),
  and [DistanceRestraintForce](@ref distance_restraint_force) can be subscribed.

## Reference

- Python: [apocharmm.ForceManager](@ref python_force_manager),
  [apocharmm.PeriodicBoundaryCondition](@ref python_periodic_boundary_condition),
  and [apocharmm.VdwType](@ref python_vdw_type).
- The native class, streams and storage, subscription mechanics, the C ABI, and
  errors: [ForceManager Internals](@ref force_manager_internals).
