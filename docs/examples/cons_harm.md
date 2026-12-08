# Harmonic Positional Restraints {#example_cons_harm}

`examples/cons_harm.py` restrains the two ions of a sodium chloride pair to
their starting positions with a `HarmonicRestraintForce`, and checks that
Langevin dynamics leaves the distance between them where it started.

## Running the Script

```text
python3 examples/cons_harm.py
```

## The Script

@include cons_harm.py

## What to Look For

- The restraint selects every atom (`select("all")`) and takes its reference
  positions from the input coordinates. It is subscribed to the context's
  force manager, so every later force evaluation includes it.
- The dynamics runs 14 segments of 1000 steps, multiplying the force constant
  by 10 after each, from 1e-8 to 1e5 kilocalories per mole per square
  angstrom. The ramp demonstrates the restraint taking hold; it is not a
  recommended protocol.
- The script prints the starting distance `r0` and the final distance `r`, and
  its `assert` requires them to agree within 0.01 angstroms.

## Related Pages

- [HarmonicRestraintForce](@ref harmonic_restraint_force) describes the
  restraint, its energy, and its units.
- [Atom Selection and Atom References](@ref atom_selection) describes the
  selection expressions.
- [ForceManager](@ref force_manager) describes subscribed forces.
- [CUDA Integrators](@ref cuda_integrators) describes the Langevin thermostat.
