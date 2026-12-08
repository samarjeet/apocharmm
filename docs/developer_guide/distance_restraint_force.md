# DistanceRestraintForce Internals {#distance_restraint_force_internals}

[TOC]

This page covers the native `DistanceRestraintForce` template, the C ABI, and
how term endpoints cross the language layers. The restraint model, its
parameters, and Python usage are described on the
[DistanceRestraintForce](@ref distance_restraint_force) page.

## Native C++ Usage

Like the other apoCHARMM restraints, `DistanceRestraintForce` is constructed
from a `CharmmPSF`:

```cpp
DistanceRestraintForce(psf)
```

It copies only the atom count and retains no PSF.

The native C++ method accepts:

```cpp
std::vector<std::array<AtomReference, 2>>
```

The C++ `addRestraint()` condition argument defaults to
`DistanceRestraintCondition::NONE`. The C ABI and Python API require an explicit
condition value.

## Endpoints Across the Language Layers

All public C++, C, and Python term-creation interfaces require topology-aware
`AtomReference` endpoints. There is no public distance-restraint interface that
accepts raw integer endpoint pairs.

The C ABI accepts parallel arrays of borrowed `apo_atom_reference` handles. The
Python method accepts sequences containing two live `AtomReference` wrappers per
pair and passes their borrowed handles through that typed C ABI. Python does not
pre-extract raw endpoint indices for restraint registration.

For every endpoint, the native force extracts `getAtomIndex()` and stores only
that zero-based integer in its existing flattened index storage. It retains no
`AtomReference`, public C handle, Python wrapper, or source `CharmmPSF` after
`addRestraint()` returns.

Topology provenance is deliberately ignored. The force does not call
`hasSameTopology()` and does not require the endpoints of a pair to originate
from the same native PSF object.

The Python wrapper places the two endpoint-handle sequences and coefficients in
temporary arrays. The C ABI borrows the handles and copies temporary native
`AtomReference` values; the native force then extracts and stores only their
zero-based indices. After successful return, no Python wrapper, public C handle,
native `AtomReference`, or source topology is retained. Closing or destroying
the references does not invalidate the stored restraint.

## clear Versus reset

The native C++ `clear()` operation clears accumulated force, energy, and virial
output. It does not remove restraint terms and does not restore the scale.

`reset()` removes all restraint terms and restores the scale to one. It does not
substitute for output clearing.

The C ABI and Python wrapper expose `reset()` for configuration replacement.
Normal C and Python calculations rely on `ForceManager` and `CharmmContext` to
drive output clearing and force evaluation.

## Important Behavior and Limitations

Deviations at the limit of the arithmetic precision are still classified by
their exact sign, for example, with `CT = double`:

```text
D = +2.220446049250313e-16
D = -4.440892098500626e-16
```

Do not add an epsilon or tolerance to either selector.

The kernel uses the arithmetic type `CT` for the force arithmetic, including
the per-term reduction, the deviation `D`, and its one-sided classification,
and for each term's energy value, which is converted to double before it is
added to the energy storage, so the sum over terms is double. The native
library instantiates `float` and `double`; the C ABI and Python API use
`float`, so they form `D` and classify it in single precision.

Closing a still-subscribed Python wrapper destroys its identifying C handle but
does not by itself remove the manager's native subscription.

The wrapper and native object provide no internal host-thread synchronization.
Serialize configuration, subscription changes, calculation, reset,
unsubscription, and closure.

## Cross-Language Interfaces

The native C++ interface is declared in:

```text
include/DistanceRestraintForce.h
```

The C ABI is declared in:

```text
capi/include/apocharmm_c/DistanceRestraintForce.h
```

The AtomReference-only term-creation entry point is:

```text
apo_distance_restraint_force_add_restraint
```

The Python wrapper and condition enumeration are implemented in:

```text
python/apocharmm/distance_restraint_force.py
python/apocharmm/enums.py
```

## Reference

### Native C++

- [DistanceRestraintForce](@ref DistanceRestraintForce)
- [AtomReference](@ref AtomReference)
- [ForceManager](@ref ForceManager)

### C ABI

- [apo_distance_restraint_force](@ref apo_distance_restraint_force)
- [apo_distance_restraint_condition](@ref apo_distance_restraint_condition)
- [apo_distance_restraint_force_create](@ref apo_distance_restraint_force_create)
- [apo_distance_restraint_force_destroy](@ref apo_distance_restraint_force_destroy)
- [apo_distance_restraint_force_set_scale](@ref apo_distance_restraint_force_set_scale)
- [apo_distance_restraint_force_add_restraint](@ref apo_distance_restraint_force_add_restraint)
- [apo_distance_restraint_force_reset](@ref apo_distance_restraint_force_reset)
- [apo_force_manager_subscribe_distance_restraint_force](@ref apo_force_manager_subscribe_distance_restraint_force)
- [apo_force_manager_unsubscribe_distance_restraint_force](@ref apo_force_manager_unsubscribe_distance_restraint_force)

### Related subsystems

- [ApoCharmmError Internals](@ref apocharmm_error_internals) describes
  cross-language validation and error propagation.
