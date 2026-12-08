# Distance Restraints {#example_distance_restraint}

`examples/distance_restraint.py` adds three distance-restraint terms to a
protein with one `DistanceRestraintForce`, and runs 10,000 steps of Langevin
dynamics with them.

## Running the Script

```text
python3 examples/distance_restraint.py
```

## The Script

@include distance_restraint.py

## What to Look For

- The system is `test/data/1lvz.psf` with the CHARMM36m protein parameters in
  `toppar/par_all36m_prot.prm`. Holonomic constraints are off, so the N-H bond
  lengths that the terms restrain are not held fixed.
- `selectAtom()` returns an `AtomReference` to exactly one atom: here the
  N-terminal nitrogen `N` of segment `A000` and its hydrogens `HT1` and `HT2`.
  The terms take these references rather than atom indices.
- The three terms are a harmonic term on the distance r(N, HT1), a harmonic
  term on the difference r(N, HT1) - r(HT1, HT2), and a fourth-power term on
  r(N, HT2)^6 that is active only where its deviation is not negative
  (`POSITIVE`). Each reference value is the starting value minus a small
  offset (0.05, 0.05, and 0.5), so every term starts slightly displaced and
  the `POSITIVE` term is active from the start. `setScale(0.5)` halves all
  three.
- The script prints nothing besides the timer report.

## Related Pages

- [DistanceRestraintForce](@ref distance_restraint_force) describes the terms
  and their parameters.
- [Atom Selection and Atom References](@ref atom_selection) describes
  `selectAtom()` and atom references.
- [ForceManager](@ref force_manager) describes subscribed forces.
