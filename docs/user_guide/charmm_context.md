# CharmmContext {#charmm_context}

[TOC]

## Purpose

`apocharmm.CharmmContext` holds the state of one molecular system:
coordinates, charges, velocities, masses, the box, the periodic boundary
condition and crystal type, the random seed for velocities, and the
degree-of-freedom count. It evaluates forces through its
[ForceManager](@ref force_manager), and integrators and minimizers work on a
context.

The context is also where a [CharmmPsf](@ref charmm_psf), a
[CharmmParameters](@ref charmm_parameters) set, and the force manager come
together. Once everything the force manager needs is present, the context
initializes it.

## Restrictions

- `PeriodicBoundaryCondition.UNSET` and `CrystalType.UNSET` are unconfigured
  sentinels, not aperiodic systems. Runnable systems use `P1` or `P21`, and a
  Langevin piston or a restart file needs `CUBIC`, `TETRAGONAL`, or
  `ORTHORHOMBIC`.
- The Langevin piston rejects fixed atoms, and the integrators reject a water or
  SHAKE group that is only partly fixed.

## Quick Start

```{.py}
from pathlib import Path

import apocharmm as apo

data = Path("test/data")

parameters = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf(data / "waterbox.psf")
coordinates = apo.CharmmCrd(data / "waterbox.crd")

context = apo.CharmmContext(psf, parameters)
context.setCrystalType(apo.CrystalType.CUBIC)
context.setBoxDimensions((50.0, 50.0, 50.0))
context.setCoordinates(coordinates)
context.calculatePotentialEnergy(print_energy=True)
```

Run the example from the repository root. The final call computes forces,
potential energy, and virial and writes a CHARMM-style energy table to standard
output.

## Construction and Required State

There are two ways to construct a context:

1. `CharmmContext(psf, parameters)`. The context creates its own
   `ForceManager`, imports the PSF charges, masses, and fixed atoms, and waits
   for valid box dimensions before force-manager initialization.
2. `CharmmContext(force_manager)`. The context imports any PSF already present
   in the manager, with its charges, masses, and fixed atoms, as well as the
   parameters, box, and periodic-boundary state. A complete uninitialized
   manager is initialized during construction.

Holonomic constraints are on by default. To run without them, call
`useHolonomicConstraints(False)` once the context has a PSF and a force
manager, and before attaching an integrator, which reads the setting when it
is attached.

The force manager is complete, and is initialized, when the context has a
`ForceManager`, a PSF, parameters, and exactly three finite positive box
dimensions. Coordinates are not required for that, and the periodic boundary
condition defaults to `P1`. `PeriodicBoundaryCondition.UNSET` is rejected by
`setPeriodicBoundaryCondition()`.

Crystal symmetry is independent of periodic-boundary selection and edge lengths.
Call `setCrystalType()` on the context with `CUBIC`, `TETRAGONAL`, or
`ORTHORHOMBIC` before configuring a Langevin piston or reading/writing restart
state. The default `UNSET` is an unusable crystal configuration and does not
select an aperiodic system. Change the type only between completed propagation
calls, with no concurrent context use or subscriber callback in progress.
Repeating the current type is allowed and validates the current box.
A cubic box requires equal X, Y, and Z lengths. A tetragonal box requires equal
X and Y lengths. An orthorhombic crystal may also have equal edges and remains
orthorhombic. No type is inferred from the lengths.

You may select the type before setting lengths, or after compatible lengths have
been supplied. `setBoxDimensions()` validates subsequent length updates against
the selected type. Piston and restart operations additionally validate the
current crystal box. The DCD cell record contains the orthogonal lattice matrix
rather than a crystal-type label and does not require a selected type.

For cubic heating followed by orthorhombic dynamics, keep the same context and
call `setCrystalType(ORTHORHOMBIC)` after the heating call finishes. Equal cubic
edge lengths are already valid orthorhombic lengths. If a piston is attached,
explicitly call its `initialize()` before using it again, then configure the
new phase's piston masses; scalar friction is retained unless changed explicitly.
Alternatively, attach a new piston to the context. Reinitializing the existing
integrator preserves its accumulated step count; a newly constructed integrator
starts a separate count. Type selection itself preserves coordinates, atomic velocities,
and random seeds; it does not require regenerating atomic velocities. Piston
initialization rebuilds dependent piston and half-step state. Do not change
the context type from inside a propagation callback.

For custom nonbonded configuration, call `setKappa()`, `setCutoff()`,
`setCtonnb()`, `setCtofnb()`, `setFFTGrid()`, `setPmeSplineOrder()`, and
`setVdwType()` before the operation that supplies the final initialization
prerequisite, so the forces are built once. In the PSF/parameter construction
path, setting valid box dimensions normally triggers initialization.

Coordinates can be supplied before or after the box. If coordinates are already
present when initialization occurs, setup finishes by image-centering the
coordinates and building the neighbor list. A later successful coordinate
update rebuilds the neighbor list when the manager was already initialized.

The degree-of-freedom count is established by `useHolonomicConstraints()` and is
recomputed automatically after successful force-manager initialization. It is
three per free atom minus the holonomic constraints. The integrators subtract
the net translations that they remove and compute temperatures from their own
count (see [CUDA Integrators](@ref cuda_integrators)).

## Data and Units

The per-atom data use these shapes:

| State | Shape | Component order | Units |
|---|---|---|---|
| Coordinates and charges | `(N, 4)` | `x, y, z, charge` | angstrom, elementary charge |
| Coordinates | `(N, 3)` | `x, y, z` | angstrom |
| Velocities and inverse masses | `(N, 4)` | `vx, vy, vz, 1/mass` | angstrom per AKMA time, reciprocal atomic mass unit |
| Velocities | `(N, 3)` | `vx, vy, vz` | angstrom per AKMA time |
| Masses | `(N,)` | atom order | atomic mass unit |
| Box dimensions | `(3,)` | X, Y, Z | angstrom |
| FFT grid | `(3,)` | X, Y, Z | dimensionless grid points |

`setCoordinates()` accepts a [CharmmCrd](@ref coordinates) or nested rows.
Coordinate-only setters preserve charge. Charge-only setters preserve
coordinates. Velocity-only setters preserve inverse mass. Mass setters store
the reciprocal and preserve velocity.

Temperature uses kelvin. Kappa uses inverse angstroms. Cutoff, `ctonnb`, and
`ctofnb` use angstroms. Volume uses cubic angstroms. Potential energy uses
kilocalories per mole. Force uses kilocalories per mole per angstrom.

`getVelocityMass()` returns inverse mass in the fourth component, not mass.

## Behavior and Limitations

`setCoordinatesCharges()` and `setCoordinates()` image groups and rebuild the
neighbor list when the force manager is already initialized. Charge-only
changes do not rebuild it.

`assignVelocitiesAtTemperature()` draws from the context's random generator,
so successive calls give new velocities. It does not remove center-of-mass
motion or rescale the result, and fixed atoms receive zero velocity. The
constructors seed the generator with an unpredictable value. `setRandomSeed()`
seeds it again, so setting the same seed repeats the sequence for the same
temperature, masses, and atom order.

An attached integrator starts its next `propagate()` from coordinates and
velocities changed after attachment, by a setter,
`assignVelocitiesAtTemperature()`, or a minimization (see
[CUDA Integrators](@ref cuda_integrators)).

`setFixedAtoms()` fixes the selected atoms (CHARMM `CONS FIX`): each call
replaces the fixed set, and an empty selection frees every atom. A PSF's IMOVE
fields set the starting set. Fixed atoms keep their positions in minimization
(see [CUDA Minimizers](@ref cuda_minimizers)) and dynamics. The context zeroes
their forces after every evaluation, once the virial has been accumulated, and
integrators zero their velocities and displacements before they propagate.
Fixed atoms anchor the system, so the integrators remove no center-of-mass
motion while any atom is fixed; each free atom contributes three degrees of
freedom, and only constraints that involve a free atom are subtracted.
Interactions among fixed
atoms are still computed; they add a constant to the energy and leave the
forces on free atoms unchanged. CHARMM drops the nonbonded pairs between fixed
atoms from its lists, so its energies differ from apoCHARMM's by their constant
contribution. SETTLE cannot constrain a partly fixed water and SHAKE cannot
constrain a group whose hydrogens are only partly fixed, so integrators reject
those configurations; the minimizers accept them, because their SHAKE
iterations weight each atom on its own. `CudaLangevinPistonIntegrator` rejects
fixed atoms, because its pressure coupling rescales every coordinate.

`writeCoordinates()` writes the current coordinates as an extended (`EXT`)
CHARMM coordinate card, with the PSF's residue names, atom names, segment
identifiers, and residue identifiers. Residue numbers advance where the segment
or residue identifier changes, and every weight is zero, since the context
stores no per-atom weights. [CharmmCrd](@ref coordinates) reads the file back.

`calculatePotentialEnergy()` also calculates forces and virial; read them, and
the aggregate energy, through the attached `ForceManager` from
`getForceManager()`.

Configuration setters for kappa, cutoff, `ctonnb`, `ctofnb`, FFT grid, PME
spline order, and van der Waals model pass the value to the force manager. Once
the manager is initialized, a change marks the affected forces, and they are
rebuilt before the next force calculation.

## Related Examples

- [Energy Evaluation](@ref example_energy) builds a context and prints its
  energy.
- [Minimization](@ref example_minimization) fixes atoms with `setFixedAtoms()`
  and writes the result with `writeCoordinates()`.
- [NVE Dynamics with Leapfrog](@ref example_nve_leap_frog) assigns velocities
  and turns on holonomic constraints before attaching an integrator.
- [NPT Dynamics with the Langevin Piston](@ref example_npt_langevin_piston)
  selects the cubic crystal type the piston needs.

## Related Pages

- [ForceManager](@ref force_manager) performs bonded, direct-space, reciprocal,
  and subscribed force calculations.
- [CharmmPsf](@ref charmm_psf) supplies topology, charges, masses, and fixed
  atoms.
- [CharmmParameters](@ref charmm_parameters) supplies force-field parameters.
- [CharmmCrd](@ref coordinates) reads starting coordinates.
- [CUDA Integrators](@ref cuda_integrators) and
  [CUDA Minimizers](@ref cuda_minimizers) work on a context.

## Reference

- Python: [apocharmm.CharmmContext](@ref python_charmm_context),
  [apocharmm.PeriodicBoundaryCondition](@ref python_periodic_boundary_condition),
  [apocharmm.CrystalType](@ref python_crystal_type), and
  [apocharmm.VdwType](@ref python_vdw_type).
- The native class, the C ABI, ownership, errors, and the setup lifecycle:
  [CharmmContext Internals](@ref charmm_context_internals).
