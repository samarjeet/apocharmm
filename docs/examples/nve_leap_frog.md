# NVE Dynamics with Leapfrog {#example_nve_leap_frog}

`examples/nve_leap_frog.py` runs 1000 steps of constant-energy dynamics of the
water box with the leapfrog integrator and prints CHARMM's `DYNA` energy blocks
as it goes.

## Running the Script

```text
python3 examples/nve_leap_frog.py
```

## The Script

@include nve_leap_frog.py

## What to Look For

- The context assigns velocities at 300 K before the integrator is attached,
  and holonomic constraints keep the waters rigid.
- Dynamics with particle-mesh Ewald needs the center-of-mass motion removed at
  an interval; the script removes it every 1000 steps.
- The `DynaSubscriber` has no file name, so it writes to standard output: the
  header and a step-0 block when the run starts, then a block every 100 steps.
  The total energy (`TOTEner`) stays nearly constant while the kinetic
  (`TOTKe`) and potential (`ENERgy`) energies exchange.
- After the run, the script prints the average and the instantaneous
  temperature.

## Related Pages

- [CUDA Integrators](@ref cuda_integrators) describes the integrators.
- [Subscriber](@ref subscriber) describes the `DYNA` output.
- [CharmmContext](@ref charmm_context) describes velocity assignment and
  holonomic constraints.
- [NVE Dynamics with Velocity Verlet](@ref example_nve_velocity_verlet) runs the
  same system with the velocity Verlet integrator.
