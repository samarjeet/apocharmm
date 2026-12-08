# NVE Dynamics with Velocity Verlet {#example_nve_velocity_verlet}

`examples/nve_velocity_verlet.py` runs 1000 steps of constant-energy dynamics of
the water box with the velocity Verlet integrator and prints CHARMM's `DYNA`
energy blocks as it goes. It is the run of
[NVE Dynamics with Leapfrog](@ref example_nve_leap_frog) with
`CudaVelocityVerletIntegrator` in place of `CudaLeapFrogIntegrator`.

## Running the Script

```text
python3 examples/nve_velocity_verlet.py
```

## The Script

@include nve_velocity_verlet.py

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

- [CUDA Integrators](@ref cuda_integrators) describes the integrators,
  including how velocity Verlet starts and steps.
- [Subscriber](@ref subscriber) describes the `DYNA` output.
- [CharmmContext](@ref charmm_context) describes velocity assignment and
  holonomic constraints.
