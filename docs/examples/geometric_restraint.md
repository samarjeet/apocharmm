# Geometric Restraints {#example_geometric_restraint}

`examples/geometric_restraint.py` puts a plane, a cylinder, and a sphere term on
a sodium chloride pair with one `GeometricRestraintForce`, and reports the
energy and the forces they add. It evaluates energies only; it runs no
dynamics.

## Running the Script

```text
python3 examples/geometric_restraint.py
```

## The Script

@include geometric_restraint.py

## What to Look For

- The context selects the `P1` periodic boundary condition explicitly, because
  geometric restraints require it. `P1` is also the default.
- The script evaluates the pair without restraints first and keeps that energy
  and those forces. The force manager reports only totals, so the restraint's
  share is the difference.
- The plane term (`RCM`) holds the center of mass of the pair on the plane
  z = 0. The cylinder term (`ATOMWISE`, `INSIDE`) pulls each ion back toward
  the z axis once it is more than 3 angstroms away. The sphere term
  (`ATOMWISE`, `OUTSIDE`) pushes the chloride outward while it is closer than
  5.5 angstroms to the origin.
- The script prints the energies without and with the restraint and the
  restraint energy, all in kilocalories per mole, and the restraint force on
  each ion.

## Related Pages

- [GeometricRestraintForce](@ref geometric_restraint_force) describes the
  terms, the activation modes, and the selection modes.
- [Atom Selection and Atom References](@ref atom_selection) describes
  `select()` and `selectAtom()`.
- [ForceManager](@ref force_manager) describes subscribed forces and the
  totals it reports.
