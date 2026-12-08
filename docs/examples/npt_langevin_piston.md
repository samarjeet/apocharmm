# NPT Dynamics with the Langevin Piston {#example_npt_langevin_piston}

`examples/npt_langevin_piston.py` heats the water box at constant pressure,
equilibrates it, and then runs it at a higher reference pressure, with the
Langevin piston and Nose-Hoover temperature control. It times the heating and
the equilibration with `Timer` objects.

## Running the Script

```text
python3 examples/npt_langevin_piston.py
```

## The Script

@include npt_langevin_piston.py

## What to Look For

- The crystal type is cubic, so the piston has one box degree of freedom and
  `setPistonMass()` takes one mass, the estimate from `estimatePistonMass()`.
  The piston and thermostat mass estimates read the context's masses, so they
  come after `setCharmmContext()`.
- Heating: velocities are reassigned every 100 steps at a temperature that
  rises from 30 K to 300 K in 2 K increments, and the run then continues to
  50,000 steps, with a piston friction of 20 ps^-1. Each `propagate()` after a
  reassignment starts from the new velocities.
- Equilibration: 100,000 steps with the averages reset and the piston friction
  set to zero.
- Production: a new piston integrator with a reference pressure of 7 atm on
  each diagonal element runs 21 segments of 10,000 steps.
- After each stage and each segment, the script prints the box lengths and the
  average temperature, pressure, and pressure tensor. The heating and the
  equilibration each end with a `TIMER>` line.

## Related Pages

- [CUDA Integrators](@ref cuda_integrators) describes the Langevin piston, its
  masses and friction, and the pressure.
- [CharmmContext](@ref charmm_context) describes the crystal types and velocity
  assignment.
- [Timer and Timer Report](@ref timer) describes the `TIMER>` lines and the
  report at exit.
