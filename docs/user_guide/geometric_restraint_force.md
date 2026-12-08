# GeometricRestraintForce {#geometric_restraint_force}

[TOC]

## Purpose

`apocharmm.GeometricRestraintForce` provides harmonic restraints relative to
planes, infinite cylinders, and spheres. One object can combine geometries,
activation modes, and independent-atom or center-of-mass selections. Overlapping
selections and repeated terms contribute additively. The model is given under
Scientific Explanation.

## Restrictions

- Only the harmonic potential is available.
- The force manager accepts the restraint only under the `P1` periodic boundary
  condition, which is the default.
- Evaluations use the raw coordinates, without unwrapping or minimum-image
  displacement (see Behavior and Limitations).
- The restraint is not part of the virial, so it does not enter the pressure.
- From Python, the geometry, the centers, the gradients, and the energy of each
  atom or center are evaluated in single precision.

## Quick Start

This example uses repository test data and assumes it is run from the
repository root. It restrains the mass-weighted X coordinate of a
sodium/chloride pair toward one angstrom. The constructor obtains the masses
from the PSF.

```{.py}
import apocharmm as apo

parameters = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf("test/data/nacl_pair.psf")
coordinates = apo.CharmmCrd("test/data/nacl_pair.cor")

context = apo.CharmmContext(psf, parameters)
context.setPeriodicBoundaryCondition(apo.PeriodicBoundaryCondition.P1)
context.setBoxDimensions((50.0, 50.0, 50.0))
context.setCoordinates(coordinates)

selector = apo.AtomSelector(psf)
selection = selector.select("all")

restraint = apo.GeometricRestraintForce(psf)
restraint.addPlane(
    selection,
    origin=[0.0, 0.0, 0.0],
    direction=[1.0, 0.0, 0.0],
    force_constant=2.0,
    offset=1.0,
    activation=apo.GeometricRestraintActivation.SYMMETRIC,
    selection_mode=apo.GeometricRestraintSelectionMode.RCM,
)

force_manager = context.getForceManager()
force_manager.subscribe(restraint)

context.calculatePotentialEnergy(print_energy=True)

force_manager.unsubscribe(restraint)
restraint.close()
```

Setting `P1` before the box makes the requirement explicit; `P1` is also the
default. The context initializes its force manager once it has the box.
Subscription then initializes the restraint with the manager's atom count and
box. Normal manager evaluation clears the requested outputs and includes the
restraint's energy and gradient; the restraint adds nothing to the virial. The
printed energy table includes the ordinary force field as well as MMFP, which
it prints in the `GEO` column of the `MMFP>` line, as CHARMM does; it is not an
isolated restraint-energy report.

## Construction and Required State

`GeometricRestraintForce(psf)` requires a PSF with a positive atom count and a
complete finite mass vector. The atom count is fixed for the object's lifetime.
The constructor copies the masses and creates the `mmfp` energy term. Initially
there are no terms, and stored box lengths are zero.

Each geometry accepts an `AtomSelection` with the same represented atom count
or an `AtomReference` with an in-range zero-based index. Only extracted indices
are retained. A valid empty selection is a no-op after parameter validation.
`addPlane()`, `addCylinder()`, and `addSphere()` take every argument
explicitly: the atoms, the origin or center, the direction of a plane or
cylinder, the force constant, the offset, the activation, and the selection
mode.

A restraint may be subscribed before or after the force manager is
initialized. The manager accepts it only under
`PeriodicBoundaryCondition.P1`; while the restraint is subscribed, a change of
the context or the manager to `P21` is rejected and leaves the previous
configuration in place. `UNSET` is an invalid sentinel, not an aperiodic mode.
Unsubscribing does not reset the restraint, which can be subscribed again.

## Data and Units

For a restraint with `N` atoms:

| Quantity | Python | Meaning and units |
|---|---|---|
| Atoms | `AtomSelection` representing `N` atoms, or `AtomReference` | Zero-based atom membership |
| Origin or center | Iterable of 3 `float()`-convertible values | Finite `[x, y, z]`, angstroms |
| Plane normal or cylinder axis | Iterable of 3 `float()`-convertible values | Finite dimensionless direction, normalized on addition |
| Force constant | `float()`-convertible value | Signed `K`, kilocalories per mole per square angstrom |
| Offset | `float()`-convertible value | Signed `D`, angstroms |
| Activation | `GeometricRestraintActivation` | `SYMMETRIC`, `INSIDE`, or `OUTSIDE` |
| Selection mode | `GeometricRestraintSelectionMode` | `ATOMWISE` or `RCM` |
| Masses | Iterable of `N` `float()`-convertible values | Finite signed masses, normally atomic mass units |
| Box | Supplied through `CharmmContext` or `ForceManager` | Positive finite `[x, y, z]` lengths, angstroms |

A direction must have a positive finite length; a zero direction cannot define
a normal or an axis. The energy is reported under the `mmfp` term in
kilocalories per mole.

## Behavior and Limitations

### Coordinates and imaging

The supported manager configuration is orthorhombic `P1`. Evaluations use the
supplied raw Cartesian coordinates: selected atoms are not unwrapped, and
atom-to-reference or center-to-reference displacements are not minimum-imaged.
Changing only the stored box lengths leaves the geometric contribution
unchanged. Other force-field contributions can still change with the box.

Through [CharmmContext](@ref charmm_context), coordinate updates and
neighbor-list rebuilds first move each PSF group whose arithmetic center lies
outside the half-box range by one box length, so the restraint sees those
image-centered coordinates. CHARMM moves primary coordinates this way only when
image centering is requested with `IMAGE BYSEG`, `IMAGE BYRES`,
`IMAGE BYGROUP`, or `IMAGE BYATOM`; otherwise its GEO terms use the
coordinates as given.

### Virial

The restraint contributes no virial. CHARMM forms its internal virial before it
evaluates GEO restraints, so their forces enter neither that virial nor the
pressure derived from it. The terms are also anchored at fixed points in space,
and their net force need not vanish, so a coordinate-gradient moment would
depend on the choice of origin.

### Changing terms and masses

Term addition, `setMasses()`, and `reset()` remain available after
subscription and take effect at the next evaluation without resubscription.
`setMasses()` validates every installed `RCM` selection before it replaces the
force-wide mass vector; a rejected replacement leaves the previous masses in
effect. `reset()` removes all terms and keeps the masses, the box, and the
current output; it is not output clearing. After reset, new terms may be added
immediately.

### Precision

From Python, the geometry, the `RCM` reductions and centers, the per-atom
gradient sums, and the energy at each atom of an atomwise term or at each `RCM`
center are evaluated in single precision. These energies are converted to
double before they are summed. Coordinates also arrive in single precision,
which limits `RCM` centers whose signed masses nearly cancel.

## Related Examples

- [Geometric Restraints](@ref example_geometric_restraint) uses the same pair.
  One restraint holds an `RCM` plane term, an atomwise cylinder term for both
  ions, and a sphere term for the chloride selected with `selectAtom()`. The
  example subscribes the restraint once and reports its energy and forces as
  the change in the `ForceManager` aggregates from an unrestrained evaluation.

## Scientific Explanation

### Geometries and activation

For position `r`, reference `c`, and normalized direction `n`, define:

```text
u = r - c
s = dot(n, u)
p = u - dot(n, u) * n
```

The geometry determines the reaction coordinate `q` and its gradient:

| Geometry and mode | Reaction coordinate | Coordinate gradient |
|---|---|---|
| Plane, SYMMETRIC | `q = s` | `n` |
| Plane, INSIDE or OUTSIDE | `q = abs(s)` | `sign(s) * n`, with `+n` at zero |
| Cylinder | `q = norm(p)` | `p / q` |
| Sphere | `q = norm(u)` | `u / q` |

For an active evaluation with force constant `K` and offset `D`:

```text
Delta = q - D
U_mmfp = (K / 2) * Delta^2
gradient = K * Delta * grad(q)
physical_force = -gradient
```

`INSIDE` is active when `q > D`, `OUTSIDE` when `q < D`, and `SYMMETRIC`
has no one-sided gate. Equality contributes zero. Positive, zero, and negative
finite force constants and offsets are accepted. A one-sided plane uses its
absolute slab distance, rather than a signed half-space coordinate.

Cylinder and sphere evaluations are suppressed completely when their computed
squared radial distance is at or below `1e-10` square angstroms. This check
precedes activation and includes the exact cylinder axis or sphere center.
For other active evaluations, the arithmetic computes
`(0.5 * K) * (Delta * Delta)`. A computed zero energy, including underflow to
zero, suppresses the gradient even when energy output is disabled.

### Atomwise and RCM application

`ATOMWISE` evaluates every selected atom independently and ignores masses.
`RCM` evaluates once at the signed mass-weighted center, then distributes the
center gradient:

```text
M = sum over selected atoms i of m_i
R = (sum over selected atoms i of m_i * r_i) / M
gradient_i = (m_i / M) * gradient_R
```

One force-wide mass vector serves every RCM term. Finite positive, zero, and
negative individual masses are accepted. Every nonempty RCM selection requires
a finite nonzero signed total and finite mass fractions. Negative totals and
tiny nonzero totals are accepted within that arithmetic envelope. A zero-mass
member receives no gradient; a negative member receives a signed share.

## Related Pages

- [Atom Selection and Atom References](@ref atom_selection) describes typed
  atom membership and single-atom references.
- [CharmmPsf](@ref charmm_psf) supplies the initial atom count and masses.
- [ForceManager](@ref force_manager) evaluates subscribed restraints with the
  other forces.
- [CharmmContext](@ref charmm_context) supplies coordinates and drives
  evaluation.
- [HarmonicRestraintForce](@ref harmonic_restraint_force) restrains individual
  Cartesian references.
- [HarmonicCenterOfMassRestraintForce](@ref harmonic_center_of_mass_restraint_force)
  restrains the raw geometric or mass-weighted center of a selection.

## Reference

- Python: [apocharmm.GeometricRestraintForce](@ref python_geometric_restraint_force),
  [apocharmm.GeometricRestraintActivation](@ref python_geometric_restraint_activation),
  and
  [apocharmm.GeometricRestraintSelectionMode](@ref python_geometric_restraint_selection_mode).
- The native template, its evaluation pipeline, the C ABI, and errors:
  [GeometricRestraintForce Internals](@ref geometric_restraint_force_internals).
