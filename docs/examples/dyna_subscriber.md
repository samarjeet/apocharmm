# DYNA Energy Output {#example_dyna_subscriber}

`examples/dyna_subscriber.py` writes CHARMM's `DYNA` energy blocks to files
during two short runs of the water box, and prints each file after its run.
The first run is constant-pressure dynamics with the Langevin piston, and the
second is constant-temperature Langevin dynamics with a harmonic restraint on
one oxygen.

## Running the Script

```text
python3 examples/dyna_subscriber.py
```

## The Script

@include dyna_subscriber.py

## What to Look For

- The 200-step constant-pressure run writes a block every 50 steps to
  `tmp_dyna_subscriber_npt.out`: the header and a step-0 block when the run
  starts, then the later blocks. Every block has the pressure (`PRESS>`), and
  the step-0 block shows the pressure of the starting state. With the piston,
  each block also has an `XTLE>` line with the extended-system energies, the
  surface tension, and the piston temperature.
- The restraint holds the oxygen of the water nearest the box center at its
  position in the input coordinates. The first run moved it, so the restraint
  energy is nonzero from the step-0 block on, in a `CONSTR>` line.
- The 50-step constant-temperature run creates its `DynaSubscriber` without a
  report frequency, so the subscriber writes a block every 10 steps to
  `tmp_dyna_subscriber_nvt.out`.
- Each `with` block closes its subscriber at the end, and `unsubscribe()`
  detaches the subscriber from the integrator before that.

## Related Pages

- [Subscriber](@ref subscriber) describes the `DYNA` output and its schedule.
- [CUDA Integrators](@ref cuda_integrators) describes the Langevin piston and
  the Langevin thermostat.
- [HarmonicRestraintForce](@ref harmonic_restraint_force) describes the
  restraint.
- [Atom Selection and Atom References](@ref atom_selection) describes the
  selection expression.
